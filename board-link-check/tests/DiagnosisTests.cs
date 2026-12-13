using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Windows.Forms;
internal sealed class FakeProbe:IProbe
{
    internal UsbInventory Usb=new UsbInventory{Available=true};
    internal CommandResult List=new CommandResult{ExitCode=0,Output="List of devices attached\n",Error=""};
    internal Dictionary<string,CommandResult> Models=new Dictionary<string,CommandResult>();
    internal int ShellCalls;
    public UsbInventory ReadUsb(){return Usb;}
    public CommandResult RunAdb(params string[] args)
    {
        if(args.Length==2&&args[0]=="devices")return List;
        if(args.Length==5&&args[0]=="-s"&&args[2]=="shell"&&args[3]=="cat /proc/device-tree/model")throw new Exception("Unexpected command layout");
        if(args.Length==4&&args[0]=="-s"&&args[2]=="shell"&&args[3]==ModelInspection.Script)return new CommandResult{ExitCode=0,Output=ModelFixtures.Good()};
        if(args.Length==4&&args[0]=="-s"&&args[2]=="shell"&&args[3]=="cat /proc/device-tree/model")
        {ShellCalls++;return Models.ContainsKey(args[1])?Models[args[1]]:new CommandResult{ExitCode=1,Output="",Error="Not a board"};}
        throw new Exception("Unexpected or non-read-only ADB command");
    }
}
internal static class DiagnosisTests
{
    static int count;
    static CheckReport Expect(FakeProbe probe,string code,bool connected=false)
    {
        CheckReport report=Diagnostics.Check(probe);
        if(report.Code!=code||report.Connected!=connected||report.Solutions==null||report.Solutions.Length==0||String.IsNullOrWhiteSpace(report.Details))throw new Exception("Expected "+code+" got "+report.Code);
        count++;return report;
    }
    static FakeProbe Listed(string serial,string state,string model)
    {
        var probe=new FakeProbe();probe.List.Output+=""+serial+"\t"+state+" product:test\n";
        if(model!=null)probe.Models[serial]=new CommandResult{ExitCode=0,Output=model};return probe;
    }
    [STAThread] static int Main()
    {
        try
        {
            Expect(new FakeProbe(),"not_detected");
            var unknown=new FakeProbe();unknown.Usb.Available=false;Expect(unknown,"not_detected");
            var timeout=new FakeProbe();timeout.List.TimedOut=true;Expect(timeout,"adb_timeout");
            var failed=new FakeProbe();failed.List.ExitCode=1;Expect(failed,"adb_failed");
            Expect(Listed("board","offline",null),"adb_offline");
            Expect(Listed("phone","unauthorized",null),"adb_unauthorized");
            Expect(Listed("phone","device","Android phone"),"other_device");
            Expect(Listed("phone","device",null),"shell_failed");
            var network=Listed("192.168.1.2:5555","device","Luckfox Pico Ultra");Expect(network,"other_device");if(network.ShellCalls!=0)throw new Exception("Network device queried");
            var success=Listed("usb-board","device","Luckfox Pico Ultra\0\r\n");Expect(success,"connected",true);
            success.Usb.Available=false;Expect(success,"connected",true);
            var mixed=Listed("phone","device","Android phone");mixed.List.Output+="usb-board\tdevice\n";mixed.Models["usb-board"]=new CommandResult{ExitCode=0,Output="Luckfox Pico Ultra"};Expect(mixed,"connected",true);
            var multi=Listed("usb-board-1","device","Luckfox Pico Ultra");multi.List.Output+="usb-board-2\tdevice\n";multi.Models["usb-board-2"]=new CommandResult{ExitCode=0,Output="Luckfox Pico Ultra W"};if(Expect(multi,"connected",true).ConfirmedBoards.Length!=2)throw new Exception("Multiple boards lost");
            var driver=new FakeProbe();driver.Usb.Devices.Add(new UsbDevice{Name="Rockchip device",Id="USB\\VID_2207",Service="",ErrorCode=28});Expect(driver,"usb_driver");
            var flash=new FakeProbe();flash.Usb.Devices.Add(new UsbDevice{Name="Rockusb device",Id="USB\\VID_2207",Service="rockusb",ErrorCode=0});Expect(flash,"flash_interface");
            var usb=new FakeProbe();usb.Usb.Devices.Add(new UsbDevice{Name="Rockchip ADB interface",Id="USB\\VID_2207",Service="WinUSB",ErrorCode=0});Expect(usb,"usb_no_adb");
            // Construct every popup without opening real device managers or ADB.
            if(Environment.OSVersion.Platform==PlatformID.Win32NT)
            {
            using(var popup=new SolutionDialog(Diagnostics.Check(driver)))
            {
                if(!popup.Controls.OfType<TableLayoutPanel>().Any())throw new Exception("Missing solutions layout");
                var root=(TableLayoutPanel)popup.Controls[0];var text=root.Controls.OfType<RichTextBox>().Single();
                if(!text.ReadOnly||!text.Text.Contains("代码 28")||!root.Controls.OfType<FlowLayoutPanel>().Single().Controls.OfType<Button>().Any(b=>b.DialogResult==DialogResult.Retry))throw new Exception("Solutions popup is incomplete");
            }
            var constructor=typeof(CheckWindow).GetConstructor(BindingFlags.Instance|BindingFlags.NonPublic,null,Type.EmptyTypes,null);
            using(var form=(Form)constructor.Invoke(new object[0]))
                if(form.ClientSize.Width<750||form.Controls.Count!=1)throw new Exception("Checker window layout invalid");
            }
            Console.WriteLine("DIAGNOSIS_TESTS_PASSED "+count+" scenarios; UI construction runs on Windows only");return 0;
        }
        catch(Exception error){Console.Error.WriteLine(error);return 1;}
    }
}
