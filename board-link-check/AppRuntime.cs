using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;

internal static class AppRuntime
{
    private static string cached;
    internal static string Prepare()
    {
        lock(typeof(AppRuntime))
        {
            if(cached!=null)return cached;
            string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"LuckfoxLinkCheck","ADB-20261206-v1");
            using(var mutex=new Mutex(false,"Local\\LuckfoxLinkCheckADB20261206v1"))
            {
                bool acquired;
                try{acquired=mutex.WaitOne(90000);}catch(AbandonedMutexException){acquired=true;}
                if(!acquired)throw new IOException("开发板连接组件正在初始化，请稍后重试。");
                try
                {
                    if(!File.Exists(Path.Combine(root,"ready.txt")))
                    {
                        Directory.CreateDirectory(root);
                        using(var stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Check.Adb.zip"))
                        using(var zip=new ZipArchive(stream,ZipArchiveMode.Read))
                        foreach(var entry in zip.Entries)
                        {
                            if(entry.FullName.EndsWith("/"))continue;
                            string path=Path.GetFullPath(Path.Combine(root,entry.FullName.Replace('/',Path.DirectorySeparatorChar)));
                            if(!path.StartsWith(Path.GetFullPath(root)+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new IOException("Invalid runtime path.");
                            Directory.CreateDirectory(Path.GetDirectoryName(path));entry.ExtractToFile(path,true);
                        }
                        File.WriteAllText(Path.Combine(root,"ready.txt"),"ADB tools only. No food model.");
                    }
                    cached=root;return cached;
                }
                finally{mutex.ReleaseMutex();}
            }
        }
    }
}
