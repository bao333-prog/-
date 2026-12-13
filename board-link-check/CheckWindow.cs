using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal sealed class CheckWindow:Form
{
    private static readonly Color Green=Color.FromArgb(39,84,61),Muted=Color.FromArgb(106,118,106);
    private readonly Label title=new Label{Dock=DockStyle.Fill,Text="准备检测",Font=new Font("Microsoft YaHei UI",21,FontStyle.Bold),ForeColor=Green};
    private readonly Label summary=new Label{Dock=DockStyle.Fill,Text="启动后会自动检测开发板连接。",ForeColor=Muted};
    private readonly Label usb=Row(),adb=Row(),board=Row(),model=Row();
    private readonly TextBox details=new TextBox{Dock=DockStyle.Fill,Multiline=true,ReadOnly=true,ScrollBars=ScrollBars.Vertical,BackColor=Color.White,Font=new Font("Microsoft YaHei UI",9),BorderStyle=BorderStyle.FixedSingle};
    private readonly Button retry=Button("重新检测",true),solutions=Button("查看解决办法",false),manager=Button("设备管理器",false),copy=Button("复制报告",false),save=Button("保存报告",false);
    private CheckReport report;
    private bool busy,closing;
    [STAThread] private static int Main(string[] args)
    {
        AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling",false);
        AppContext.SetSwitch("Switch.System.IO.BlockLongPaths",false);
        try
        {
            if(args.Length==2&&(args[0]=="--check"||args[0]=="--check-model"))
            {
                CheckReport result=Diagnostics.Check(new LiveProbe());
                File.WriteAllText(args[1],new JavaScriptSerializer().Serialize(result),new UTF8Encoding(false));
                if (!result.Connected) return 2;
                return args[0]=="--check-model" && !result.ModelReady ? 3 : 0;
            }
            if(args.Length>0)throw new ArgumentException("Unknown command line option.");
            Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);Application.Run(new CheckWindow());return 0;
        }
        catch(Exception error)
        {
            if(args.Length==2)File.WriteAllText(args[1],error.ToString(),new UTF8Encoding(false));
            else MessageBox.Show(error.Message,"开发板连接检测",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
    private CheckWindow()
    {
        Text="箱见 · 连接与模型检测";Font=new Font("Microsoft YaHei UI",10);ClientSize=new Size(850,735);MinimumSize=new Size(770,690);StartPosition=FormStartPosition.CenterScreen;BackColor=Color.FromArgb(244,245,240);AutoScaleMode=AutoScaleMode.Font;
        var root=new TableLayoutPanel{Dock=DockStyle.Fill,Padding=new Padding(26),ColumnCount=1,RowCount=6};root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        foreach(int h in new[]{65,95,145,29,0,53})root.RowStyles.Add(h==0?new RowStyle(SizeType.Percent,100):new RowStyle(SizeType.Absolute,h));Controls.Add(root);
        root.Controls.Add(new Label{Dock=DockStyle.Fill,Text="箱见  /  连接与模型检测",Font=new Font("Microsoft YaHei UI",21,FontStyle.Bold),ForeColor=Green},0,0);
        var banner=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=2,Padding=new Padding(14,10,14,8),BackColor=Color.FromArgb(232,239,225),Margin=new Padding(0,0,0,10)};banner.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));banner.RowStyles.Add(new RowStyle(SizeType.Absolute,36));banner.RowStyles.Add(new RowStyle(SizeType.Percent,100));banner.Controls.Add(title,0,0);banner.Controls.Add(summary,0,1);root.Controls.Add(banner,0,1);
        var stages=new TableLayoutPanel{Dock=DockStyle.Fill,ColumnCount=1,RowCount=4,Padding=new Padding(10),BackColor=Color.White,Margin=new Padding(0,0,0,8)};stages.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        for(int i=0;i<4;i++)stages.RowStyles.Add(new RowStyle(SizeType.Percent,25));stages.Controls.Add(usb,0,0);stages.Controls.Add(adb,0,1);stages.Controls.Add(board,0,2);stages.Controls.Add(model,0,3);root.Controls.Add(stages,0,2);
        root.Controls.Add(new Label{Dock=DockStyle.Fill,Text="检测报告 · 连接与模型状态分别验证",ForeColor=Muted},0,3);root.Controls.Add(details,0,4);
        var actions=new FlowLayoutPanel{Dock=DockStyle.Fill,WrapContents=false,Padding=new Padding(0,10,0,0)};actions.Controls.AddRange(new Control[]{retry,solutions,manager,copy,save});root.Controls.Add(actions,0,5);
        solutions.Enabled=copy.Enabled=save.Enabled=false;
        Shown+=async delegate{await RunCheck();};retry.Click+=async delegate{await RunCheck();};
        solutions.Click+=async delegate{if(report==null)return;using(var dialog=new SolutionDialog(report))if(dialog.ShowDialog(this)==DialogResult.Retry)await RunCheck();};
        manager.Click+=delegate{OpenDeviceManager(this);};
        copy.Click+=delegate{if(report!=null)try{Clipboard.SetText(ReportText(report));}catch(Exception e){MessageBox.Show(this,e.Message,"无法复制报告");}};
        save.Click+=delegate{
            if(report==null)return;
            using(var dialog=new SaveFileDialog{Filter="文本报告|*.txt|JSON 报告|*.json",FileName="开发板连接检测-"+DateTime.Now.ToString("yyyyMMdd-HHmmss")+".txt"})
            if(dialog.ShowDialog(this)==DialogResult.OK)try{File.WriteAllText(dialog.FileName,dialog.FilterIndex==2?new JavaScriptSerializer().Serialize(report):ReportText(report),new UTF8Encoding(true));}catch(Exception e){MessageBox.Show(this,e.Message,"无法保存报告");}
        };
        FormClosed+=delegate{closing=true;};
    }
    private static Label Row(){return new Label{Dock=DockStyle.Fill,Text="等待检测…",TextAlign=ContentAlignment.MiddleLeft,AutoEllipsis=true,ForeColor=Muted};}
    internal static Button Button(string text,bool primary)
    {
        var b=new Button{Text=text,AutoSize=true,MinimumSize=new Size(100,34),FlatStyle=FlatStyle.Flat,BackColor=primary?Green:Color.White,ForeColor=primary?Color.White:Green,Margin=new Padding(0,0,9,0)};b.FlatAppearance.BorderColor=Color.FromArgb(188,205,180);return b;
    }
    internal static string ReportText(CheckReport value)
    {
        return value.Details+"\r\n\r\n建议步骤：\r\n"+String.Join("\r\n\r\n",Array.ConvertAll(value.Solutions,(text)=>text))+"\r\n\r\n程序只读取设备、板型号与项目模型文件，不运行推理、不改写板内文件。";
    }
    private async Task RunCheck()
    {
        if(busy||closing)return;busy=true;bool again=false;
        retry.Enabled=solutions.Enabled=copy.Enabled=save.Enabled=false;title.Text="正在检测…";title.ForeColor=Green;summary.Text="检查 USB、ADB、板型号及项目模型文件，请稍候。";usb.Text="Windows USB：查询中…";adb.Text="ADB：等待查询…";board.Text="开发板响应：等待查询…";model.Text="板内模型：等待确认连接…";
        try
        {
            report=await Task.Run(()=>Diagnostics.Check(new LiveProbe()));if(closing)return;
            title.Text=report.Title;title.ForeColor=report.Connected&&report.ModelReady?Green:Color.FromArgb(155,91,43);summary.Text=report.Summary;
            usb.Text="Windows USB："+report.UsbStage;adb.Text="ADB："+report.AdbStage;board.Text="开发板响应："+report.BoardStage.Replace("\r\n","；");model.Text="板内模型："+report.ModelStage;model.ForeColor=report.ModelReady?Green:Muted;details.Text=report.Details;
            if(!report.Connected||!report.ModelReady)using(var popup=new SolutionDialog(report))again=popup.ShowDialog(this)==DialogResult.Retry;
        }
        catch(Exception error){if(!closing){title.Text="检测未完成";summary.Text=error.Message;MessageBox.Show(this,"检测遇到异常："+error.Message+"\n请重新运行或保存当前报告。","检测未完成",MessageBoxButtons.OK,MessageBoxIcon.Warning);}}
        finally{busy=false;if(!closing){retry.Enabled=true;solutions.Enabled=copy.Enabled=save.Enabled=report!=null;}}
        if(again&&!closing)await RunCheck();
    }
    internal static void OpenDeviceManager(IWin32Window owner)
    {
        try{Process.Start(new ProcessStartInfo("mmc.exe","devmgmt.msc"){UseShellExecute=true});}catch(Exception error){MessageBox.Show(owner,"无法打开设备管理器："+error.Message+"\n也可以按 Win+X，选择设备管理器。","设备管理器");}
    }
}
internal sealed class SolutionDialog:Form
{
    internal SolutionDialog(CheckReport report)
    {
        Text="连接排查 · "+report.Title;Font=new Font("Microsoft YaHei UI",10);ClientSize=new Size(660,535);MinimumSize=new Size(620,480);StartPosition=FormStartPosition.CenterParent;BackColor=Color.FromArgb(244,245,240);ShowInTaskbar=false;
        var root=new TableLayoutPanel{Dock=DockStyle.Fill,Padding=new Padding(22),ColumnCount=1,RowCount=4};root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));root.RowStyles.Add(new RowStyle(SizeType.Absolute,42));root.RowStyles.Add(new RowStyle(SizeType.Absolute,58));root.RowStyles.Add(new RowStyle(SizeType.Percent,100));root.RowStyles.Add(new RowStyle(SizeType.Absolute,48));Controls.Add(root);
        root.Controls.Add(new Label{Dock=DockStyle.Fill,Text=report.Title,Font=new Font("Microsoft YaHei UI",17,FontStyle.Bold),ForeColor=Color.FromArgb(39,84,61)},0,0);
        root.Controls.Add(new Label{Dock=DockStyle.Fill,Text=report.Summary,ForeColor=Color.FromArgb(90,107,87)},0,1);
        var steps=new RichTextBox{Dock=DockStyle.Fill,ReadOnly=true,BackColor=Color.White,BorderStyle=BorderStyle.None,Font=Font,DetectUrls=false,ScrollBars=RichTextBoxScrollBars.Vertical};
        var text=new StringBuilder();for(int i=0;i<report.Solutions.Length;i++)text.Append((i+1)+". "+report.Solutions[i]+"\n\n");steps.Text=text.ToString();root.Controls.Add(steps,0,2);
        var buttons=new FlowLayoutPanel{Dock=DockStyle.Fill,FlowDirection=FlowDirection.RightToLeft,Padding=new Padding(0,12,0,0),WrapContents=false};
        var retry=CheckWindow.Button("重新检测",true);retry.DialogResult=DialogResult.Retry;
        var close=CheckWindow.Button("返回报告",false);close.DialogResult=DialogResult.Cancel;
        var manager=CheckWindow.Button("设备管理器",false);manager.Click+=delegate{CheckWindow.OpenDeviceManager(this);};
        buttons.Controls.AddRange(new Control[]{retry,close,manager});root.Controls.Add(buttons,0,3);AcceptButton=retry;CancelButton=close;
    }
}
