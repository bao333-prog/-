using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal static class WebHost
{
    private static readonly Encoding Utf8=new UTF8Encoding(false);
    private static readonly Dictionary<string,byte[]> Assets=new Dictionary<string,byte[]>();
    [STAThread] private static int Main(string[] args)
    {
        try
        {
            AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling",false);
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths",false);
            if(args.Length==3&&args[0]=="--check")
            {File.WriteAllText(args[2],Json(BoardClient.Classify(File.ReadAllBytes(args[1]))),Utf8);return 0;}
            if(args.Length==2&&args[0]=="--runtime-check")
            {File.WriteAllText(args[1],AppRuntime.Prepare(),Utf8);return 0;}
            if(args.Length==2&&args[0]=="--serve-check"){Serve(args[1]);return 0;}
            if(args.Length!=0)throw new ArgumentException("Unknown command line option.");
            Serve(null);return 0;
        }
        catch(Exception error)
        {
            if(args.Length>=2)File.WriteAllText(args[args.Length-1],error.ToString(),Utf8);
            else MessageBox.Show(error.Message,"箱见 · 网页版",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
    private static string Json(object value){return new JavaScriptSerializer().Serialize(value);}
    private static void LoadAssets()
    {
        foreach(string name in new[]{"index.html","styles.css","app.js","icon.svg"})
        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Web."+name))
        using(var buffer=new MemoryStream()){stream.CopyTo(buffer);Assets[name]=buffer.ToArray();}
    }
    private static void Reply(NetworkStream stream,int status,string type,byte[] data)
    {
        string headers="HTTP/1.1 "+status+" Response\r\nContent-Type: "+type+"\r\nContent-Length: "+data.Length
            +"\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY"
            +"\r\nReferrer-Policy: no-referrer\r\nPermissions-Policy: camera=(self), microphone=()"
            +"\r\nContent-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
            +"\r\nConnection: close\r\n\r\n";
        byte[] bytes=Encoding.ASCII.GetBytes(headers);stream.Write(bytes,0,bytes.Length);stream.Write(data,0,data.Length);
    }
    private static void ReplyJson(NetworkStream stream,int status,object data){Reply(stream,status,"application/json; charset=utf-8",Utf8.GetBytes(Json(data)));}
    private static string Header(string[] lines,string name)
    {
        string prefix=name+":";foreach(string line in lines.Skip(1))if(line.StartsWith(prefix,StringComparison.OrdinalIgnoreCase))return line.Substring(prefix.Length).Trim();return "";
    }
    private static string[] ReadHeaders(NetworkStream stream)
    {
        using(var buffer=new MemoryStream())
        {
            int tail=0;
            while(tail!=0x0d0a0d0a)
            {
                int next=stream.ReadByte();if(next<0||buffer.Length>=16384)throw new IOException("Invalid request.");
                buffer.WriteByte((byte)next);tail=(tail<<8)|next;
            }
            return Encoding.ASCII.GetString(buffer.ToArray()).Split(new[]{"\r\n"},StringSplitOptions.None);
        }
    }
    private static void Serve(string endpointFile)
    {
        LoadAssets();var listener=new TcpListener(IPAddress.Loopback,0);listener.Start();
        try
        {
            string host="127.0.0.1:"+((IPEndPoint)listener.LocalEndpoint).Port;
            string origin="http://"+host,prefix="/"+Guid.NewGuid().ToString("N")+"/";
            if(endpointFile==null)Process.Start(new ProcessStartInfo(origin+prefix){UseShellExecute=true});
            else File.WriteAllText(endpointFile,origin+prefix,Utf8);
            DateTime touched=DateTime.UtcNow;bool quit=false;
            while(!quit&&DateTime.UtcNow-touched<TimeSpan.FromMinutes(10))
            {
                if(!listener.Pending()){Thread.Sleep(40);continue;}
                using(TcpClient client=listener.AcceptTcpClient())
                using(NetworkStream stream=client.GetStream())
                {
                    stream.ReadTimeout=10000;stream.WriteTimeout=10000;
                    try
                    {
                        string[] lines=ReadHeaders(stream),request=lines[0].Split(' ');
                        if(request.Length!=3||Header(lines,"Host")!=host||!request[1].StartsWith(prefix,StringComparison.Ordinal))
                        {ReplyJson(stream,404,new{error="Not found"});continue;}
                        string path=request[1].Substring(prefix.Length);
                        if(request[0]=="GET")
                        {
                            if(path=="")path="index.html";
                            byte[] asset;
                            if(!Assets.TryGetValue(path,out asset)){ReplyJson(stream,404,new{error="Not found"});continue;}
                            touched=DateTime.UtcNow;
                            string mime=path.EndsWith(".css")?"text/css; charset=utf-8":path.EndsWith(".js")?"text/javascript; charset=utf-8":path.EndsWith(".svg")?"image/svg+xml":"text/html; charset=utf-8";
                            Reply(stream,200,mime,asset);continue;
                        }
                        if(Header(lines,"Transfer-Encoding")!=""){ReplyJson(stream,400,new{error="Unsupported request encoding"});continue;}
                        int bodyLength=0;
                        string lengthHeader=Header(lines,"Content-Length");
                        if(lengthHeader!=""&&(!Int32.TryParse(lengthHeader,NumberStyles.None,CultureInfo.InvariantCulture,out bodyLength)||bodyLength<0||bodyLength>150528))
                        {ReplyJson(stream,413,new{error="Request body too large"});continue;}
                        var requestBody=new byte[bodyLength];int bodyRead=0;
                        while(bodyRead<bodyLength){int got=stream.Read(requestBody,bodyRead,bodyLength-bodyRead);if(got<=0)break;bodyRead+=got;}
                        if(bodyRead!=bodyLength){ReplyJson(stream,400,new{error="图片传输不完整。"});continue;}
                        if(request[0]!="POST"||Header(lines,"Origin")!=origin)
                        {ReplyJson(stream,403,new{error="Origin rejected"});continue;}
                        touched=DateTime.UtcNow;
                        switch(path)
                        {
                            case "api/ping":ReplyJson(stream,200,new{ok=true});break;
                            case "api/quit":ReplyJson(stream,200,new{ok=true});quit=true;break;
                            case "api/status":
                                try{BoardInfo info=BoardClient.Probe();ReplyJson(stream,200,new{connected=true,serial=info.Serial,version=info.Version,checkpoint=info.Checkpoint});}
                                catch(Exception e){ReplyJson(stream,200,new{connected=false,message=e.Message});}
                                break;
                            case "api/classify":
                                if(bodyLength!=150528){ReplyJson(stream,400,new{error="图片必须为 224×224 RGB。"});break;}
                                try{ReplyJson(stream,200,BoardClient.Classify(requestBody));}
                                catch(Exception e){ReplyJson(stream,502,new{error=e.Message});}
                                break;
                            default:ReplyJson(stream,404,new{error="Not found"});break;
                        }
                    }
                    catch(IOException){}
                    catch(SocketException){}
                }
            }
        }
        finally{listener.Stop();}
    }
}
