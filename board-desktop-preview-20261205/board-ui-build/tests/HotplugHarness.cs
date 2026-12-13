using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
class HotplugHarness
{
    static void Wait(Func<bool> condition,string message)
    {
        var watch=Stopwatch.StartNew();
        while(watch.Elapsed.TotalSeconds<15) {Application.DoEvents(); if(condition())return;Thread.Sleep(25);}
        throw new Exception(message);
    }
    static T Field<T>(object obj,string name) {return (T)obj.GetType().GetField(name,BindingFlags.Instance|BindingFlags.NonPublic).GetValue(obj);}
    [STAThread] static int Main(string[] args)
    {
        if(args.Length==1&&args[0]=="--frames")
        {
            using(var frame=new Bitmap(80,60)) using(var memory=new MemoryStream())
            {
                using(var graphics=Graphics.FromImage(frame)) graphics.Clear(Color.DarkGreen);
                frame.Save(memory,ImageFormat.Jpeg);byte[] jpeg=memory.ToArray();
                using(var writer=new BinaryWriter(Console.OpenStandardOutput()))
                    while(true) {writer.Write(jpeg.Length);writer.Write(jpeg);writer.Flush();Thread.Sleep(55);}
            }
        }
        try
        {
            Application.EnableVisualStyles();
            bool connected=false;int captures=0;
            var devices=new List<CameraDevice>{new CameraDevice("integrated","Integrated camera"),new CameraDevice("usb-test","icspring camera")};
            using(var host=new Form {ShowInTaskbar=false,Opacity=0,ClientSize=new Size(700,500)})
            using(var panel=new CameraPanel(i=>new ProcessStartInfo(Application.ExecutablePath,"--frames"),()=>connected?devices:new List<CameraDevice>()) {Dock=DockStyle.Fill})
            {
                panel.PhotoCaptured=bytes=> {captures++;return Task.FromResult(0);};
                host.Controls.Add(panel);host.Show();panel.Open();
                var button=Field<Button>(panel,"capture");var list=Field<ComboBox>(panel,"devices");var toggle=Field<Button>(panel,"toggle");
                Wait(()=>list.Items.Count==0&&!button.Enabled,"No camera state failed");
                connected=true;Wait(()=>button.Enabled,"Camera connection did not start frames");
                if(((CameraDevice)list.SelectedItem).Id!="usb-test")throw new Exception("External camera preference failed");
                button.PerformClick();Wait(()=>captures==1&&button.Enabled,"Capture callback failed");
                connected=false;Wait(()=>list.Items.Count==0&&!button.Enabled&&Field<CancellationTokenSource>(panel,"session")==null,"Unplug did not stop capture");
                if(Field<byte[]>(panel,"displayedFrame")!=null)throw new Exception("Stale frame survived unplug");
                connected=true;Wait(()=>button.Enabled,"Replug did not recover camera");
                toggle.PerformClick();Wait(()=>!button.Enabled&&Field<CancellationTokenSource>(panel,"session")==null,"Manual stop failed");
                connected=false;Wait(()=>list.Items.Count==0,"Stopped camera unplug list failed");
                connected=true;Wait(()=>list.Items.Count==2,"Stopped camera replug list failed");
                if(Field<CancellationTokenSource>(panel,"session")!=null)throw new Exception("Manual stop was ignored after replug");
                host.Close();
            }
            Console.WriteLine("HOTPLUG_SIMULATION_PASSED: connect capture unplug stale_frame_clear reconnect manual_stop external_preference"); return 0;
        }
        catch(Exception e) {Console.Error.WriteLine(e);return 1;}
    }
}
