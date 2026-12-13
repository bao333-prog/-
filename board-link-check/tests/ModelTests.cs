using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;

internal static class ModelFixtures
{
    internal static string Good(int index=0,Dictionary<string,string> changes=null,string backup=null)
    {
        var model=ModelInspection.Known[index];
        var fields=new Dictionary<string,string>{{"LCM_VERSION","1"},{"DIR","1"},{"RUNNER_FILE","1"},{"RUNNER_READ","1"},{"RUNNER_EXEC","1"},{"WEIGHTS_FILE","1"},{"WEIGHTS_READ","1"},{"WEIGHTS_SIZE",model.Bytes.ToString()},{"WEIGHTS_SHA256",model.Weights},{"RUNNER_SHA256",model.Runner}};
        if(changes!=null)foreach(var pair in changes)fields[pair.Key]=pair.Value;
        return String.Join("\n",fields.Select(p=>p.Key+"="+p.Value))+(backup==null?"":"\nBACKUP="+backup)+"\nLCM_END=1\n";
    }
}
internal sealed class ModelProbe:IProbe
{
    internal string Output=ModelFixtures.Good();
    internal int Exit;
    internal bool Timeout,Throw;
    internal int ModelCalls;
    public UsbInventory ReadUsb(){return new UsbInventory{Available=true};}
    public CommandResult RunAdb(params string[] args)
    {
        if(args.SequenceEqual(new[]{"devices","-l"}))return new CommandResult{ExitCode=0,Output="List of devices attached\nTEST_BOARD\tdevice usb:1-1\n"};
        if(args.SequenceEqual(new[]{"-s","TEST_BOARD","shell","cat /proc/device-tree/model"}))return new CommandResult{ExitCode=0,Output="Luckfox Pico Ultra\0"};
        if(args.SequenceEqual(new[]{"-s","TEST_BOARD","shell",ModelInspection.Script}))
        {ModelCalls++;if(Throw)throw new IOException("Disconnected");return new CommandResult{ExitCode=Exit,TimedOut=Timeout,Output=Output,Error="test"};}
        throw new Exception("Unexpected / non-read-only command");
    }
}
internal static class ModelTests
{
    private static int passed;
    private static ModelCheck Expect(string output,string status,bool ready=false)
    {
        var probe=new ModelProbe{Output=output};var result=ModelInspection.Check(probe,"TEST_BOARD");
        if(result.Status!=status||result.Ready!=ready||result.Solutions.Length==0)throw new Exception("Expected "+status+" got "+result.Status);
        passed++;return result;
    }
    private static string Change(string key,string value){return ModelFixtures.Good(0,new Dictionary<string,string>{{key,value}});}
    static int Main(string[] args)
    {
        try
        {
            if(args.Length==2&&args[0]=="--dump-script"){File.WriteAllText(args[1],ModelInspection.Script,new UTF8Encoding(false));return 0;}
            if(args.Length==3&&args[0]=="--parse")
            {
                var result=ModelInspection.Check(new ModelProbe{Output=File.ReadAllText(args[1])},"TEST_BOARD");
                File.WriteAllText(args[2],new System.Web.Script.Serialization.JavaScriptSerializer().Serialize(result));return 0;
            }
            Expect(ModelFixtures.Good(),"verified",true);Expect(ModelFixtures.Good(1),"verified",true);
            var directory=Expect(Change("DIR","0"),"missing_directory");if(directory.Solutions.All(s=>!s.Contains("不代表全盘")))throw new Exception("Missing scope limitation");
            Expect(ModelFixtures.Good(0,new Dictionary<string,string>{{"RUNNER_FILE","0"},{"WEIGHTS_FILE","0"}}),"missing_both");
            Expect(Change("WEIGHTS_FILE","0"),"missing_weights");Expect(Change("RUNNER_FILE","0"),"missing_runner");
            Expect(Change("WEIGHTS_SIZE","0"),"empty_weights");Expect(Change("WEIGHTS_READ","0"),"unreadable");Expect(Change("RUNNER_READ","0"),"unreadable");Expect(Change("RUNNER_EXEC","0"),"not_executable");
            Expect(Change("WEIGHTS_SIZE","not a number"),"metadata_unavailable");
            Expect(Change("WEIGHTS_SHA256",""),"hash_unavailable");Expect(Change("RUNNER_SHA256","bad hash"),"hash_unavailable");
            Expect(Change("RUNNER_SHA256",ModelInspection.Known[1].Runner),"version_mismatch");
            Expect(Change("WEIGHTS_SHA256",ModelInspection.Known[1].Weights),"version_mismatch");
            var unknown=Expect(Change("WEIGHTS_SHA256",new string('a',64)),"unrecognized");if(!unknown.Present)throw new Exception("Present unknown weights were called absent");
            Expect(Change("RUNNER_SHA256",new string('b',64)),"unrecognized");
            Expect(Change("WEIGHTS_SIZE","6104601"),"size_mismatch");
            Expect(ModelFixtures.Good().Replace("LCM_END=1",""),"read_failed");Expect(ModelFixtures.Good()+"WEIGHTS_FILE=0\n","read_failed");
            Expect(Change("RUNNER_FILE","x"),"read_failed");
            var backup=Expect(ModelFixtures.Good(0,new Dictionary<string,string>{{"DIR","0"}},"/userdata/oven-food-backup-preserved"),"missing_directory");
            if(backup.BackupDirectories.Length!=1||!backup.Solutions.Any(s=>s.Contains("备份")))throw new Exception("Backup hint absent");
            foreach(var probe in new[]{new ModelProbe{Exit=1},new ModelProbe{Timeout=true},new ModelProbe{Throw=true}})
            {var result=ModelInspection.Check(probe,"TEST_BOARD");if(result.Ready||result.Status!="read_failed"||result.Checked)throw new Exception("Read failure false positive");passed++;}
            var connected=Diagnostics.Check(new ModelProbe{Output=Change("WEIGHTS_FILE","0")});
            if(!connected.Connected||connected.ModelReady||!connected.ModelChecked||connected.Models.Length!=1||!connected.ModelStage.Contains("缺少"))throw new Exception("Connection and model states merged");passed++;
            var ready=Diagnostics.Check(new ModelProbe());if(!ready.Connected||!ready.ModelReady||!ready.Details.Contains(ModelInspection.Known[0].Weights))throw new Exception("Report missing verified hash");passed++;
            // Verify Windows argument quoting against the standard backslash/quote parser.
            var quote=typeof(LiveProbe).GetMethod("Quote",BindingFlags.NonPublic|BindingFlags.Static);
            foreach(string input in new[]{ModelInspection.Script,"plain","with space","with\"quote","ends\\","mix\\\"quote\\"})
            {
                string encoded=(string)quote.Invoke(null,new object[]{input});
                if(Decode(encoded)!=input)throw new Exception("Windows argument quoting changed the probe");
            }
            passed++;
            Console.WriteLine("MODEL_TESTS_PASSED "+passed+" cases including connection separation and multiline quoting");return 0;
        }
        catch(Exception error){Console.Error.WriteLine(error);return 1;}
    }
    private static string Decode(string encoded)
    {
        if(encoded[0]!='"'||encoded[encoded.Length-1]!='"')throw new Exception("Missing outer quotes");
        var result=new StringBuilder();int i=1,end=encoded.Length-1;
        while(i<end)
        {
            int slashes=0;while(i<end&&encoded[i]=='\\'){slashes++;i++;}
            if(i==end){result.Append('\\',slashes/2);break;}
            if(encoded[i]=='"'){result.Append('\\',slashes/2);if(slashes%2==1)result.Append('"');i++;}
            else{result.Append('\\',slashes);result.Append(encoded[i++]);}
        }
        return result.ToString();
    }
}
