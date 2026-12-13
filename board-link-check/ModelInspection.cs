using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;

internal sealed class ModelCheck
{
    public string Serial {get;set;}
    public string Directory {get;set;}
    public bool Checked {get;set;}
    public bool Present {get;set;}
    public bool Ready {get;set;}
    public string Status {get;set;}
    public string Version {get;set;}
    public string Checkpoint {get;set;}
    public string Message {get;set;}
    public bool RunnerExists {get;set;}
    public bool WeightsExist {get;set;}
    public bool RunnerExecutable {get;set;}
    public long WeightBytes {get;set;}
    public string WeightSha256 {get;set;}
    public string RunnerSha256 {get;set;}
    public string[] BackupDirectories {get;set;}
    public string[] Solutions {get;set;}
    public string RawOutput {get;set;}
}
internal static class ModelInspection
{
    internal sealed class KnownModel
    {
        internal string Name,Checkpoint,Weights,Runner;
        internal long Bytes;
    }
    // Values verified against both original released payloads, not just runner metadata.
    internal static readonly KnownModel[] Known={
        new KnownModel{Name="S30 基础版",Checkpoint="624d7d3bd14cc79bdbddbf93d3566c7927da6ff76670f072ea944c9d1cbf0133",Bytes=6104600,Weights="0fc8afcac690b015aa74abda79dbd3ccfcd743e9361754aaed3b04c60d2222e1",Runner="3a082bd2bbd577f7d4089bf8424a42051da9fe6dcd4d0c75c97fed22098921f5"},
        new KnownModel{Name="S30 定向补强 280",Checkpoint="0258a5977b4d88f33e86d6014e0dc60a36d512b63e3ab7f9a64ce7c2f15884c4",Bytes=6104600,Weights="f9feb5a1ef381c0bd3b3c55157fc738a98f96beb3877b263407006b8e50dfba3",Runner="6637db8dab60de202cf9b5daa1ca29484d2cd87aa7984fc2892c9d17e77d2b2b"}
    };
    internal const string Script="d=/userdata/oven-food\nr=$d/food-classify-lowmem\nw=$d/weights.f32\nprintf 'LCM_VERSION=1\\n'\nif test -d \"$d\"; then echo DIR=1; else echo DIR=0; fi\nif test -f \"$r\"; then echo RUNNER_FILE=1; else echo RUNNER_FILE=0; fi\nif test -r \"$r\"; then echo RUNNER_READ=1; else echo RUNNER_READ=0; fi\nif test -x \"$r\"; then echo RUNNER_EXEC=1; else echo RUNNER_EXEC=0; fi\nif test -f \"$w\"; then echo WEIGHTS_FILE=1; else echo WEIGHTS_FILE=0; fi\nif test -r \"$w\"; then echo WEIGHTS_READ=1; else echo WEIGHTS_READ=0; fi\nif test -f \"$w\" && test -r \"$w\"; then\n n=$(wc -c < \"$w\" 2>/dev/null); printf 'WEIGHTS_SIZE=%s\\n' \"$n\"\n h=$(sha256sum \"$w\" 2>/dev/null); printf 'WEIGHTS_SHA256=%s\\n' \"${h%% *}\"\nfi\nif test -f \"$r\" && test -r \"$r\"; then\n h=$(sha256sum \"$r\" 2>/dev/null); printf 'RUNNER_SHA256=%s\\n' \"${h%% *}\"\nfi\ni=0\nfor p in /userdata/oven-food*; do\n if test -d \"$p\" && test \"$p\" != \"$d\" && test -f \"$p/weights.f32\"; then\n  printf 'BACKUP=%s\\n' \"$p\"; i=$((i+1)); if test \"$i\" -ge 12; then break; fi\n fi\ndone\necho LCM_END=1";
    private static ModelCheck Finish(ModelCheck result,string status,string message,params string[] solutions)
    {result.Status=status;result.Message=message;result.Solutions=solutions;return result;}
    private static string Hash(Dictionary<string,string> values,string key)
    {
        string value;return values.TryGetValue(key,out value)&&Regex.IsMatch(value,"^[a-fA-F0-9]{64}$")?value.ToLowerInvariant():"";
    }
    internal static ModelCheck Check(IProbe probe,string serial)
    {
        var result=new ModelCheck{Serial=serial,Directory="/userdata/oven-food",Version="未识别",WeightBytes=-1,WeightSha256="",RunnerSha256="",BackupDirectories=new string[0]};
        CommandResult command;
        try{command=probe.RunAdb("-s",serial,"shell",Script);}
        catch(Exception error){return Finish(result,"read_failed","模型检查未完成："+error.Message,"连接已确认，但模型读取未完成。等待启动完成后重新检测。","保存报告，检查 ADB shell 和 /userdata 挂载状态；本次不会把读取失败当成没有模型。");}
        result.RawOutput=(command.Output??"")+"\r\n"+(command.Error??"");
        if(command.ExitCode!=0||command.TimedOut)return Finish(result,"read_failed","连接已确认，模型文件查询失败或超时。","等待系统启动完成，重新检测。","查看报告中的实际错误；读取失败不表示板内一定没有模型。");
        var values=new Dictionary<string,string>();var backups=new List<string>();bool duplicate=false;
        foreach(string line in (command.Output??"").Split(new[]{'\r','\n'},StringSplitOptions.RemoveEmptyEntries))
        {
            int split=line.IndexOf('=');if(split<1)continue;string key=line.Substring(0,split),value=line.Substring(split+1).Trim();
            if(key=="BACKUP") {if(value.StartsWith("/userdata/oven-food",StringComparison.Ordinal)&&backups.Count<12)backups.Add(value);continue;}
            if(values.ContainsKey(key))duplicate=true;else values[key]=value;
        }
        result.BackupDirectories=backups.ToArray();
        string[] flags={"DIR","RUNNER_FILE","RUNNER_READ","RUNNER_EXEC","WEIGHTS_FILE","WEIGHTS_READ"};
        if(duplicate||!values.ContainsKey("LCM_VERSION")||values["LCM_VERSION"]!="1"||!values.ContainsKey("LCM_END")||values["LCM_END"]!="1"||flags.Any(k=>!values.ContainsKey(k)||(values[k]!="0"&&values[k]!="1")))
            return Finish(result,"read_failed","模型检查输出不完整，尚未确认模型状态。","重新连接后再检测；可能是检查期间设备断开或输出被截断。","不要根据本次不完整输出删除或覆盖任何模型。");
        result.Checked=true;result.RunnerExists=values["RUNNER_FILE"]=="1";result.WeightsExist=values["WEIGHTS_FILE"]=="1";result.RunnerExecutable=values["RUNNER_EXEC"]=="1";
        long size;string sizeText;
        if(values.TryGetValue("WEIGHTS_SIZE",out sizeText)&&Int64.TryParse(sizeText,out size)&&size>=0)result.WeightBytes=size;
        result.Present=result.WeightsExist&&result.WeightBytes>0;
        result.WeightSha256=Hash(values,"WEIGHTS_SHA256");result.RunnerSha256=Hash(values,"RUNNER_SHA256");
        KnownModel weights=Known.FirstOrDefault(v=>v.Weights==result.WeightSha256),runner=Known.FirstOrDefault(v=>v.Runner==result.RunnerSha256);
        if(weights!=null){result.Version=weights.Name;result.Checkpoint=weights.Checkpoint;}
        string backupNote=result.BackupDirectories.Length>0?"发现同级备份目录："+String.Join("、",result.BackupDirectories)+"。应先核对备份版本，再使用原交接包回退工具恢复。":"请使用原交接包的配套部署工具；部署前保留当前目录备份。";
        if(values["DIR"]=="0")return Finish(result,"missing_directory","项目部署目录不存在，未发现当前启用的模型。","检查范围为 /userdata/oven-food，不代表全盘所有位置都没有模型。",backupNote);
        if(!result.WeightsExist&&!result.RunnerExists)return Finish(result,"missing_both","项目目录存在，但权重和识别程序都未找到。",backupNote,"请部署同一版本的 weights.f32 和 food-classify-lowmem 后重新检测。");
        if(!result.WeightsExist)return Finish(result,"missing_weights","识别程序存在，但缺少 weights.f32 模型权重。",backupNote,"仅有可执行程序不代表已经部署模型；请恢复与程序相匹配的权重。");
        if(values["WEIGHTS_READ"]!="1"||(result.RunnerExists&&values["RUNNER_READ"]!="1"))return Finish(result,"unreadable","模型或程序文件不可读取，暂不能确认内容。","检查 /userdata 挂载状态及这些项目文件的访问权限。","不要把权限错误当成模型缺失；本程序不会自动修改权限。");
        if(result.WeightBytes<0)return Finish(result,"metadata_unavailable","发现权重文件，但无法确认大小。","检查板上 wc 命令和文件读取是否正常，重新检测。");
        if(result.WeightBytes==0)return Finish(result,"empty_weights","weights.f32 是空文件，当前模型未完整部署。",backupNote,"从对应版本交接包重新部署，不能仅创建一个同名空文件。");
        if(!result.RunnerExists)return Finish(result,"missing_runner","发现模型权重，但缺少配套识别程序。",backupNote,"请恢复同版本的 food-classify-lowmem 后重新检测。");
        if(!result.RunnerExecutable)return Finish(result,"not_executable","模型和程序文件存在，但识别程序没有可执行权限。","用原交接包部署工具恢复程序和权限；确认正确文件后也可由开发者手动修复权限。","本次检查不自动 chmod，不运行推理。");
        if(result.WeightSha256==""||result.RunnerSha256=="")return Finish(result,"hash_unavailable","发现模型和识别程序，但无法取得完整 SHA256，未验证可用。","检查固件是否提供 sha256sum，以及当前用户是否可读取文件。","不要仅凭文件名或大小认定模型与程序已匹配。");
        if(weights!=null&&runner!=null&&weights!=runner)return Finish(result,"version_mismatch","模型权重与识别程序属于不同版本。","当前权重是 "+weights.Name+"，识别程序是 "+runner.Name+"。",backupNote,"请成套恢复同一版，不要只覆盖单个文件。");
        if(weights==null||runner==null)return Finish(result,"unrecognized","发现模型/程序文件，但不在已验证的两版记录中。","这不一定表示文件损坏，可能是其他模型或自行重建的程序；保存报告，核对部署记录。","已收录：S30 基础版、S30 定向补强 280。只有权重与配套程序都通过哈希核对才显示已验证。","确认新模型版本后，应由开发者同步更新校验记录，不能把未知文件直接标为可用。");
        if(result.WeightBytes!=weights.Bytes)return Finish(result,"size_mismatch","权重大小与已知部署记录不一致，未验证可用。",backupNote,"检查是否在检测期间执行了部署，等待完成后重试。");
        result.Ready=true;
        return Finish(result,"verified","已找到并校验 "+weights.Name+"，权重与配套程序匹配。","已核对权重与程序 SHA256、权重大小和程序可执行权限。","可打开对应识别软件继续使用；本检查不运行推理，不代表摄像头、动态运行环境或识别准确率已验收。");
    }
}
