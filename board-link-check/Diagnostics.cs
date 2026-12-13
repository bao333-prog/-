using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Management;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

internal sealed class UsbDevice
{
    public string Name {get;set;}
    public string Id {get;set;}
    public string Service {get;set;}
    public int ErrorCode {get;set;}
}
internal sealed class UsbInventory
{
    public bool Available {get;set;}
    public string Note {get;set;}
    public List<UsbDevice> Devices {get;set;}
    internal UsbInventory(){Devices=new List<UsbDevice>();}
}
internal sealed class CommandResult
{
    public int ExitCode {get;set;}
    public bool TimedOut {get;set;}
    public string Output {get;set;}
    public string Error {get;set;}
}
internal sealed class CheckReport
{
    public string Time {get;set;}
    public bool Connected {get;set;}
    public string Code {get;set;}
    public string Title {get;set;}
    public string Summary {get;set;}
    public string[] Solutions {get;set;}
    public string UsbStage {get;set;}
    public string AdbStage {get;set;}
    public string BoardStage {get;set;}
    public UsbInventory WindowsUsb {get;set;}
    public string AdbDevices {get;set;}
    public string[] ConfirmedBoards {get;set;}
    public string Details {get;set;}
    public bool ModelChecked {get;set;}
    public bool ModelReady {get;set;}
    public string ModelStage {get;set;}
    public ModelCheck[] Models {get;set;}
}
internal interface IProbe
{
    UsbInventory ReadUsb();
    CommandResult RunAdb(params string[] args);
}
internal sealed class LiveProbe:IProbe
{
    private string tool;
    public UsbInventory ReadUsb()
    {
        UsbInventory native=WindowsUsb.Read();if(native.Available)return native;
        var task=Task.Run(()=>ReadWindowsUsb());
        if(task.Wait(10000))return task.Result;
        return new UsbInventory{Available=false,Note="Windows USB 查询超时；仍继续检测 ADB。"};
    }
    private static UsbInventory ReadWindowsUsb()
    {
        var result=new UsbInventory();
        try
        {
            var options=new System.Management.EnumerationOptions{ReturnImmediately=true,Timeout=TimeSpan.FromSeconds(8)};
            using(var query=new ManagementObjectSearcher(new ManagementScope(),new ObjectQuery("SELECT Name,PNPDeviceID,Service,ConfigManagerErrorCode,Present FROM Win32_PnPEntity WHERE PNPDeviceID LIKE 'USB%'"),options))
            using(var items=query.Get())
            foreach(ManagementObject item in items)
            using(item)
            {
                int error=item["ConfigManagerErrorCode"]==null?0:Convert.ToInt32(item["ConfigManagerErrorCode"]);
                if(error==45||item["Present"] is bool&&!(bool)item["Present"])continue;
                string name=Convert.ToString(item["Name"]),id=Convert.ToString(item["PNPDeviceID"]),service=Convert.ToString(item["Service"]);
                // Vendor and interface names are clues only. Final success requires a live board response.
                string hint=name+" "+id+" "+service;
                if(hint.IndexOf("VID_2207",StringComparison.OrdinalIgnoreCase)>=0||Regex.IsMatch(hint,"luckfox|rockchip|rockusb|maskrom",RegexOptions.IgnoreCase))
                    result.Devices.Add(new UsbDevice{Name=name,Id=id,Service=service,ErrorCode=error});
            }
            result.Available=true;result.Note="已查询当前 Windows USB 设备。";
        }
        catch(Exception error){result.Available=false;result.Note="无法读取 Windows USB 信息："+error.Message;}
        return result;
    }
    private static string Quote(string value)
    {
        // Windows CRT argument quoting; the read-only shell probe contains quotes
        // and newlines, which must survive as exactly one adb shell argument.
        var text=new StringBuilder("\"");int slashes=0;
        foreach(char c in value)
        {
            if(c=='\\'){slashes++;continue;}
            text.Append('\\',c=='\"'?slashes*2+1:slashes);text.Append(c);slashes=0;
        }
        text.Append('\\',slashes*2);text.Append('"');return text.ToString();
    }
    public CommandResult RunAdb(params string[] args)
    {
        try
        {
            if(tool==null)tool=Path.Combine(AppRuntime.Prepare(),"tools","adb","adb.exe");
            var info=new ProcessStartInfo(tool,String.Join(" ",args.Select(Quote))){UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8};
            using(var process=Process.Start(info))
            {
                var output=process.StandardOutput.ReadToEndAsync();var errors=process.StandardError.ReadToEndAsync();
                if(!process.WaitForExit(8000)){process.Kill();process.WaitForExit();return new CommandResult{ExitCode=-1,TimedOut=true,Output="",Error="ADB 请求超时。"};}
                return new CommandResult{ExitCode=process.ExitCode,Output=output.Result,Error=errors.Result};
            }
        }
        catch(Exception e){return new CommandResult{ExitCode=-1,Output="",Error=e.Message};}
    }
}
internal static class Diagnostics
{
    private static readonly string[] PhysicalSteps={
        "把数据线接到开发板标有 USB&POWER 的 Type-C 口，另一端直接接电脑 USB 口。摄像头插电脑，不要占用开发板 USB-A 口。",
        "换一根确认能传文件的数据线；能亮灯只表示有供电，不能证明数据通信正常。尽量先不用扩展坞或 USB 集线器。",
        "拔线等待 5 秒，重新插入；不要按 BOOT，等待约 30 秒让系统启动，再点「重新检测」。",
        "如果仍无反应，打开设备管理器，对比插拔前后是否出现新设备或黄色感叹号；根据实际设备名称检查驱动。",
        "如果能供电但始终没有 ADB，还需检查板内系统是否已启动、ADB 是否启用及 USB 是否为 Device 模式。先排查，不要直接重刷，以免影响现有模型。"
    };
    private static CheckReport Finish(CheckReport r,string code,string title,string summary,params string[] steps)
    {
        r.Code=code;r.Title=title;r.Summary=summary;r.Solutions=steps;
        r.Details="检测时间："+r.Time+"\r\n目标：Luckfox Pico Ultra\r\n结果："+title+"\r\n"+summary+"\r\n\r\nWindows USB："+r.UsbStage+"\r\n"+r.WindowsUsb.Note+"\r\n"
            +String.Join("\r\n",r.WindowsUsb.Devices.Select(d=>d.Name+" | "+d.Id+" | service="+d.Service+" | error="+d.ErrorCode))
            +"\r\n\r\nADB："+r.AdbStage+"\r\n"+r.AdbDevices+"\r\n\r\n板上响应："+r.BoardStage+"\r\n"+String.Join("\r\n",r.ConfirmedBoards)
            +"\r\n\r\n模型检查："+r.ModelStage+"\r\n"+String.Join("\r\n\r\n",r.Models.Select(m=>"序列号："+m.Serial+"\r\n目录："+m.Directory+"\r\n状态："+m.Status+"\r\n"+m.Message+"\r\n权重字节："+m.WeightBytes+"\r\n版本："+m.Version+"\r\n原始 checkpoint："+m.Checkpoint+"\r\n权重 SHA256："+m.WeightSha256+"\r\n程序 SHA256："+m.RunnerSha256+"\r\n备份目录："+String.Join("；",m.BackupDirectories)+"\r\n原始查询输出：\r\n"+m.RawOutput));
        return r;
    }
    internal static CheckReport Check(IProbe probe)
    {
        var r=new CheckReport{Time=DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss zzz"),Connected=false,WindowsUsb=probe.ReadUsb(),AdbDevices="",ConfirmedBoards=new string[0],BoardStage="尚未确认目标板响应",ModelStage="未检查：需先确认开发板连接",Models=new ModelCheck[0]};
        r.UsbStage=!r.WindowsUsb.Available?"无法查询（不影响继续验证 ADB）":r.WindowsUsb.Devices.Count>0?"发现 Rockchip / Luckfox 相关接口线索":"未找到 Rockchip / Luckfox 相关接口线索";
        CommandResult list=probe.RunAdb("devices","-l");r.AdbDevices=(list.Output??"")+"\r\n"+(list.Error??"");
        r.AdbStage=list.ExitCode==0&&!list.TimedOut?"ADB 工具运行正常":"ADB 工具执行失败";
        if(list.TimedOut)return Finish(r,"adb_timeout","检测超时，尚未确认连接","ADB 在规定时间内没有响应。",
            "关闭当前没有使用的安卓调试、模拟器或其他 ADB 工具后再试。程序不会主动终止其他调试会话。",
            "重新连接 USB&POWER，等待系统启动，再点「重新检测」。",
            "若持续超时，保存检测报告，检查电脑上的 ADB 服务或驱动占用情况。");
        if(list.ExitCode!=0)return Finish(r,"adb_failed","连接工具无法运行","ADB 尚未成功执行，因此不能判断开发板是否接好。",
            "把本程序放到可写目录后重开；内置 ADB 会自动准备，不需要配置 PATH。",
            "查看报告中的实际错误；若系统或组织策略阻止 ADB，请在确认工具来源后按管理员流程处理。",
            "关闭其他调试工具后重新检测；此程序不会自动重装驱动、关闭安全软件或重刷开发板。");
        var entries=Regex.Matches(list.Output??"",@"(?m)^([^\s]+)[ \t]+(device|offline|unauthorized|recovery|sideload|no permissions)(?:[ \t]+[^\r\n]*)?\r?$").Cast<Match>().ToArray();
        var boards=new List<string>();var models=new List<ModelCheck>();var other=new List<string>();bool shellFailed=false;
        foreach(Match entry in entries.Where(m=>m.Groups[2].Value=="device"))
        {
            string serial=entry.Groups[1].Value;
            // Exclude TCP/IP transports: this check reports a local USB connection.
            if(serial.Contains(":")){other.Add(serial+"（网络 ADB，未作为 USB 连接证明）");continue;}
            CommandResult model=probe.RunAdb("-s",serial,"shell","cat /proc/device-tree/model");
            string text=(model.Output??"").Replace("\0","").Trim();
            if(model.ExitCode==0&&!model.TimedOut&&text.IndexOf("Luckfox Pico Ultra",StringComparison.OrdinalIgnoreCase)>=0){boards.Add(serial+"  |  "+text);models.Add(ModelInspection.Check(probe,serial));}
            else if(model.ExitCode!=0||model.TimedOut){shellFailed=true;other.Add(serial+"：无法读取板型号；"+(model.Error??""));}
            else other.Add(serial+"："+(text.Length>0?text:"未返回 Luckfox Pico Ultra 型号"));
        }
        if(boards.Count>0)
        {
            r.Connected=true;r.ConfirmedBoards=boards.ToArray();r.BoardStage="已收到目标开发板的实时型号响应";
            r.Models=models.ToArray();r.ModelChecked=true;r.ModelReady=models.Count>0&&models.All(m=>m.Ready);
            r.ModelStage=String.Join("；",models.Select(m=>m.Serial+"："+m.Message));
            string[] actions=r.ModelReady?new[]{"模型文件与配套识别程序已匹配，可打开箱见继续使用。","本次没有运行推理；摄像头与实际识别仍需另行验收。"}:models.Where(m=>!m.Ready).SelectMany(m=>m.Solutions).Distinct().ToArray();
            return Finish(r,"connected",r.ModelReady?"连接成功，已找到并校验模型":"开发板已连接，模型需要检查",r.ModelStage,actions);
        }
        var driver=r.WindowsUsb.Devices.FirstOrDefault(d=>d.ErrorCode!=0);
        if(driver!=null)return Finish(r,"usb_driver","电脑看到了 USB 接口，但驱动状态异常",driver.Name+"：Windows 错误代码 "+driver.ErrorCode+"。这还不能确认板上系统已启动。",
            "点击「设备管理器」，找到报告列出的同名设备，查看属性中的设备状态。",
            driver.ErrorCode==28?"代码 28 表示该设备的驱动未安装：按官方 Luckfox / Rockchip 配套说明安装对应驱动，然后重新插拔。":driver.ErrorCode==22?"代码 22 表示设备被禁用：在确认选中正确开发板设备后，手动启用该设备。":"根据设备管理器给出的实际错误排查；可先换 USB 口和数据线再试。",
            "驱动正常后，不按 BOOT 重新接入 USB&POWER，等待约 30 秒，再点「重新检测」。");
        var flash=r.WindowsUsb.Devices.FirstOrDefault(d=>Regex.IsMatch((d.Name??"")+" "+(d.Service??""),"maskrom|rockusb|loader",RegexOptions.IgnoreCase));
        if(flash!=null)return Finish(r,"flash_interface","检测到烧录相关接口，正常 ADB 尚未就绪",flash.Name+"。接口名称提示可能处于烧录状态，不能仅凭名称区分 Maskrom 与 Loader，也不能据此确认一定是这块板。",
            "若这是你的开发板，退出烧录工具，松开 BOOT；拔线等待 5 秒再接回 USB&POWER，不按任何按键。",
            "等待约 30 秒启动系统，再重新检测。正常识别食材时不需要进入烧录模式。",
            "如果仍只出现烧录接口，可能是系统未正常启动或板上没有可启动系统；先保存报告并检查现有固件，不要直接覆盖模型或重刷。");
        bool offline=entries.Any(m=>m.Groups[2].Value=="offline"),unauthorized=entries.Any(m=>m.Groups[2].Value=="unauthorized");
        if(offline||unauthorized)return Finish(r,offline?"adb_offline":"adb_unauthorized",offline?"ADB 中有离线设备，开发板未确认":"ADB 中有未授权设备，开发板未确认",
            "ADB 列表中有未就绪设备，但尚未读到目标开发板型号；这些设备也可能是手机或模拟器。",
            "先对照报告的序列号，暂时断开不相关的手机、模拟器或其他 ADB 设备，避免误判。",
            "将开发板 USB&POWER 拔掉，等 5 秒重新插入，不按 BOOT，等约 30 秒后重新检测。",
            unauthorized?"若未授权设备是手机，请先断开；若确认是开发板，应检查该固件的 ADB 授权配置，不要在没有屏幕的板上盲找手机式授权弹窗。":"若确认开发板一直 offline，检查是否仍在启动、供电是否稳定，以及是否被其他调试工具占用。");
        if(other.Count>0)
        {
            r.BoardStage=String.Join("\r\n",other);
            return Finish(r,shellFailed?"shell_failed":"other_device",shellFailed?"ADB 有设备，但无法确认板上响应":"检测到了其他设备，尚未找到目标板",r.BoardStage,
                "只有实际读到 Luckfox Pico Ultra 型号，程序才会判定开发板连接成功；手机、模拟器或网络 ADB 不会冒充成功。",
                "检查开发板 USB&POWER 是否接好；重插后等约 30 秒，再重新检测。",
                "如果确认这个序列号就是板子，可能是系统尚未启动完成、固件不提供该型号节点，或 ADB shell 无法工作；保存报告进一步核对。");
        }
        if(r.WindowsUsb.Devices.Count>0)return Finish(r,"usb_no_adb","Windows 有 USB 接口线索，但 ADB 没找到开发板","尚未确认正常的板端 ADB 通信，不能据此断定线缆损坏。",
            "对照设备管理器的设备名称和报告的硬件 ID，确认这些接口是不是当前开发板。",
            "不按 BOOT 重新接入 USB&POWER，等约 30 秒启动，再重新检测。",
            "如果接口正常但 ADB 始终为空，检查固件是否启用了 ADB 以及 USB Device 模式；不要为了检测连接直接重刷。",
            "换一根确认支持数据通信的 USB 线，直接连接电脑，再试一次。");
        return Finish(r,"not_detected","尚未检测到开发板连接",r.WindowsUsb.Available?"ADB 列表为空，Windows 也未发现相关 USB 接口线索。":"ADB 未找到目标板，且 Windows USB 信息暂不可用；无法进一步判断物理连接。",PhysicalSteps);
    }
}
