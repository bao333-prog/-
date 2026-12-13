using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

internal sealed class BoardDesk : Form
{
    private static readonly Color Green=Color.FromArgb(37,83,59), Muted=Color.FromArgb(106,116,107), Paper=Color.FromArgb(244,245,240);
    private readonly PictureBox picture=new PictureBox { Dock=DockStyle.Fill, SizeMode=PictureBoxSizeMode.Zoom, BackColor=Color.FromArgb(232,238,230) };
    private readonly PictureBox tilePreview=new PictureBox { Width=94, Height=94, SizeMode=PictureBoxSizeMode.Zoom, BackColor=Paper };
    private readonly Label boardStatus=TextLabel("正在检查开发板…",10,Muted);
    private readonly Label sourceInfo=TextLabel("选择图片，或切换到摄像头拍摄一张。",10,Muted);
    private readonly Label message=TextLabel("支持 14 类食材，可在识别后手动调整。",10,Muted);
    private readonly Label resultName=TextLabel("等待识别",23,Green);
    private readonly Label resultMeta=TextLabel("先获取一张食材图片",9,Muted);
    private readonly Label draft=TextLabel("确认食材信息后，在这里查看准备摘要。",10,Muted);
    private readonly Label sourceTitle=TextLabel("01  获取食材图片",14,Green);
    private readonly Button pick=Button("＋ 选择图片",false), photoMode=Button("打开摄像头",false), clear=Button("移除图片",false), identify=Button("识别当前图片  →",true);
    private readonly Button check=Button("检查连接",false), confirm=Button("确认食材信息  →",true), save=Button("保存识别结果",false);
    private readonly ComboBox ingredient=new ComboBox { DropDownStyle=ComboBoxStyle.DropDownList, Dock=DockStyle.Fill };
    private readonly ComboBox state=new ComboBox { DropDownStyle=ComboBoxStyle.DropDownList, Dock=DockStyle.Fill };
    private readonly TextBox weight=new TextBox { Dock=DockStyle.Fill, MaxLength=8 };
    private readonly TextBox custom=new TextBox { Dock=DockStyle.Fill, MaxLength=40, Visible=false };
    private readonly Label weightError=TextLabel("选填；允许 1–50000 克",9,Muted);
    private readonly TableLayoutPanel scoreRows=new TableLayoutPanel { ColumnCount=1, Dock=DockStyle.Top, AutoSize=true };
    private readonly CameraPanel camera;
    private readonly Panel imageArea=new Panel { Dock=DockStyle.Fill, Padding=new Padding(1), BackColor=Color.FromArgb(218,225,216) };
    private readonly System.Windows.Forms.Timer poll=new System.Windows.Forms.Timer { Interval=7000 };
    private readonly ToolTip errors=new ToolTip();
    private Image image;
    private BoardResult result;
    private bool busy, probing, cameraMode, closing;
    private int edits;
    private readonly bool designPreview;

    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling",false);
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths",false);
            if(args.Length==3 && args[0]=="--check")
            {
                File.WriteAllText(args[2],new JavaScriptSerializer().Serialize(BoardClient.Classify(File.ReadAllBytes(args[1]))),new UTF8Encoding(false)); return 0;
            }
            if(args.Length==3 && args[0]=="--preprocess")
            {
                using(var input=ReadImage(args[1])) using(var tile=AppRuntime.Tile(input)) File.WriteAllBytes(args[2],AppRuntime.Pixels(tile)); return 0;
            }
            if(args.Length==2 && args[0]=="--runtime-check")
            {
                File.WriteAllText(args[1],AppRuntime.Prepare()); return 0;
            }
            Application.EnableVisualStyles(); Application.SetCompatibleTextRenderingDefault(false);
#if UI_PREVIEW
            if(args.Length==3 && args[0]=="--render-preview")
            {
                using(var form=new BoardDesk(true))
                {
                    form.LoadPicture(args[2]);
                    form.tilePreview.Image=AppRuntime.Tile(form.image);
                    form.RenderResult(new BoardResult {version="界面预览 · 示例数据",serial="PREVIEW",checkpoint="PREVIEW",
                        milliseconds=934,candidates=new[]{new Candidate{label="吐司",probability=.761},new Candidate{label="薯条",probability=.153},new Candidate{label="可颂",probability=.041}}});
                    form.boardStatus.Text="界面预览 / 示例数据，不代表实板识别结果";
                    form.ShowInTaskbar=false; form.Opacity=0; form.Show(); Application.DoEvents();
                    File.WriteAllText(args[1]+".layout.json",new JavaScriptSerializer().Serialize(new { status=form.boardStatus.Bounds.ToString(),statusParent=form.boardStatus.Parent.Bounds.ToString(),check=form.check.Bounds.ToString(),statusText=form.boardStatus.Text }));
                    using(var bitmap=new Bitmap(form.Width,form.Height)) { form.DrawToBitmap(bitmap,new Rectangle(0,0,form.Width,form.Height)); bitmap.Save(args[1]); }
                    form.Close();
                }
                return 0;
            }
#endif
            if(args.Length>0) throw new ArgumentException("Unknown command line option.");
            Application.Run(new BoardDesk(false)); return 0;
        }
        catch(Exception e)
        {
            if(args.Length>=2) File.WriteAllText(args[args.Length-1],e.ToString(),new UTF8Encoding(false));
            else MessageBox.Show(e.Message,"箱见 · 板端识别",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
    private BoardDesk(bool previewOnly)
    {
        designPreview=previewOnly;
        camera=new CameraPanel(AppRuntime.Prepare) { Dock=DockStyle.Fill, Visible=false };
        camera.PhotoCaptured=CapturePhoto;
        Text="箱见 — 板端食材识别工作台"; Font=new Font("Microsoft YaHei UI",10); BackColor=Paper;
        StartPosition=FormStartPosition.CenterScreen; ClientSize=new Size(1200,860); MinimumSize=new Size(1120,820);
        AutoScaleMode=AutoScaleMode.Font; AllowDrop=true;
        var root=new TableLayoutPanel { Dock=DockStyle.Fill, Padding=new Padding(28,20,28,18), ColumnCount=1, RowCount=4 };
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        root.RowStyles.Add(new RowStyle(SizeType.Absolute,70)); root.RowStyles.Add(new RowStyle(SizeType.Absolute,56));
        root.RowStyles.Add(new RowStyle(SizeType.Percent,100)); root.RowStyles.Add(new RowStyle(SizeType.Absolute,36));
        Controls.Add(root);
        var header=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=2, Padding=new Padding(0,0,0,12) };
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100)); header.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,190));
        var brand=TextLabel("箱见  /  食材识别工作台",23,Green); header.Controls.Add(brand,0,0);
        var tag=TextLabel("LUCKFOX  ·  板端推理",10,Green); tag.TextAlign=ContentAlignment.MiddleRight; header.Controls.Add(tag,1,0); root.Controls.Add(header,0,0);
        var connection=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=2, RowCount=1, BackColor=Color.FromArgb(232,238,228), Padding=new Padding(12,4,8,4), Margin=new Padding(0,0,0,12) };
        connection.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        connection.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100)); connection.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,116));
        connection.Controls.Add(boardStatus,0,0); check.AutoSize=false; check.Dock=DockStyle.Fill; check.Margin=Padding.Empty; connection.Controls.Add(check,1,0); root.Controls.Add(connection,0,1);
        var columns=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=2, RowCount=1, Margin=Padding.Empty };
        columns.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,61)); columns.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,39)); root.Controls.Add(columns,0,2);
        var left=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=1, RowCount=6, BackColor=Color.White, Padding=new Padding(18), Margin=new Padding(0,0,16,0) };
        left.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        foreach(int height in new[]{43,0,47,46,52,44}) left.RowStyles.Add(height==0?new RowStyle(SizeType.Percent,100):new RowStyle(SizeType.Absolute,height));
        columns.Controls.Add(left,0,0); left.Controls.Add(sourceTitle,0,0);
        imageArea.Controls.Add(picture); imageArea.Controls.Add(camera); left.Controls.Add(imageArea,0,1);
        left.Controls.Add(sourceInfo,0,2);
        var buttons=new FlowLayoutPanel { Dock=DockStyle.Fill, WrapContents=false, Margin=Padding.Empty };
        buttons.Controls.AddRange(new Control[]{pick,photoMode,clear}); left.Controls.Add(buttons,0,3);
        identify.Dock=DockStyle.Fill; identify.Margin=new Padding(0,5,0,4); left.Controls.Add(identify,0,4);
        message.AutoEllipsis=true; left.Controls.Add(message,0,5);
        var rightHost=new Panel { Dock=DockStyle.Fill, AutoScroll=true, BackColor=Color.White, Padding=new Padding(20), Margin=Padding.Empty };
        columns.Controls.Add(rightHost,1,0);
        var right=new TableLayoutPanel { Dock=DockStyle.Top, AutoSize=true, ColumnCount=1, Margin=Padding.Empty, Padding=Padding.Empty };
        right.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100)); rightHost.Controls.Add(right);
        Add(right,TextLabel("02  识别与食材信息",14,Green),36);
        var outcome=new TableLayoutPanel { Dock=DockStyle.Fill, ColumnCount=2, RowCount=2, Margin=new Padding(0,8,0,7) };
        outcome.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute,106)); outcome.ColumnStyles.Add(new ColumnStyle(SizeType.Percent,100));
        outcome.RowStyles.Add(new RowStyle(SizeType.Absolute,55)); outcome.RowStyles.Add(new RowStyle(SizeType.Percent,100));
        outcome.Controls.Add(tilePreview,0,0); outcome.SetRowSpan(tilePreview,2); outcome.Controls.Add(resultName,1,0); outcome.Controls.Add(resultMeta,1,1); Add(right,outcome,112);
        scoreRows.Margin=Padding.Empty; Add(right,scoreRows,111);
        Add(right,TextLabel("模型在 14 类中的相对置信度，可手动修改食材。",9,Muted),30);
        ingredient.Items.Add("请选择食材"); ingredient.Items.AddRange(BoardClient.Labels); ingredient.Items.Add("其他食材"); ingredient.SelectedIndex=0;
        state.Items.AddRange(new object[]{"冷藏","冷冻","常温"}); state.SelectedIndex=0;
        Add(right,Caption("食材"),24); Add(right,ingredient,33); Add(right,custom,0);
        Add(right,Caption("重量（克，可选）"),26); Add(right,weight,31); Add(right,weightError,24);
        Add(right,Caption("初始状态"),24); Add(right,state,33);
        confirm.Dock=DockStyle.Fill; confirm.Margin=new Padding(0,12,0,5); Add(right,confirm,54);
        Add(right,TextLabel("03  准备烘烤",13,Green),36); Add(right,draft,90);
        save.Dock=DockStyle.Top; Add(right,save,38);
        var footer=TextLabel("摄像头 → 电脑取图 → 开发板识别  ·  支持图片拖放  ·  识别不依赖网络",9,Muted); root.Controls.Add(footer,0,3);
        identify.Enabled=clear.Enabled=confirm.Enabled=save.Enabled=false;
        pick.Click+=delegate { using(var dialog=new OpenFileDialog { Filter="食材图片|*.jpg;*.jpeg;*.png;*.webp",Title="选择食材图片" }) if(dialog.ShowDialog(this)==DialogResult.OK) LoadPicture(dialog.FileName); };
        clear.Click+=delegate { if(!busy) SetImage(null,"图片已移除。",false); };
        photoMode.Click+=delegate { if(!busy) SwitchMode(!cameraMode); };
        identify.Click+=async delegate { await Identify(); };
        check.Click+=async delegate { await CheckBoard(true); };
        poll.Tick+=async delegate { await CheckBoard(false); };
        ingredient.SelectedIndexChanged+=delegate {
            edits++; custom.Visible=ingredient.SelectedIndex==ingredient.Items.Count-1;
            right.RowStyles[6].Height=custom.Visible?33:0; UpdateConfirm(); };
        weight.TextChanged+=delegate { UpdateConfirm(); }; custom.TextChanged+=delegate { UpdateConfirm(); }; state.SelectedIndexChanged+=delegate { UpdateConfirm(); };
        confirm.Click+=delegate {
            string name=custom.Visible?custom.Text.Trim():ingredient.Text;
            draft.Text="已确认："+name+"\n"+(weight.Text.Trim().Length>0?weight.Text.Trim()+" 克 · ":"")+state.Text+"\n请按烤箱说明书或食谱设置温度与时间。";
            draft.ForeColor=Green;
        };
        save.Click+=delegate {
            if(result==null) return;
            using(var dialog=new SaveFileDialog {Filter="识别结果 JSON|*.json",FileName="食材识别-"+DateTime.Now.ToString("yyyyMMdd-HHmmss")+".json"})
                if(dialog.ShowDialog(this)==DialogResult.OK)
                    try { File.WriteAllText(dialog.FileName,new JavaScriptSerializer().Serialize(result),new UTF8Encoding(false)); }
                    catch(Exception e) { ShowError(e.Message); }
        };
        foreach(Control target in new Control[]{this,picture})
        {
            target.AllowDrop=true;
            target.DragEnter+=delegate(object s,DragEventArgs e) { if(!busy&&e.Data.GetDataPresent(DataFormats.FileDrop)) e.Effect=DragDropEffects.Copy; };
            target.DragDrop+=delegate(object s,DragEventArgs e) { var paths=e.Data.GetData(DataFormats.FileDrop) as string[]; if(!busy&&paths!=null&&paths.Length==1) LoadPicture(paths[0]); else ShowError("请一次拖入一张图片。"); };
        }
        Shown+=async delegate { if(!designPreview) { poll.Start(); await CheckBoard(false); } };
    }
    private static Label TextLabel(string text,float size,Color color)
    {
        return new Label {Text=text,Font=new Font("Microsoft YaHei UI",size,size>=13?FontStyle.Bold:FontStyle.Regular),ForeColor=color,Dock=DockStyle.Fill,TextAlign=ContentAlignment.MiddleLeft,Margin=Padding.Empty};
    }
    private static Label Caption(string text) { return TextLabel(text,10,Color.FromArgb(48,58,50)); }
    private static Button Button(string text,bool primary)
    {
        var button=new Button {Text=text,AutoSize=true,Height=35,FlatStyle=FlatStyle.Flat,BackColor=primary?Green:Color.White,ForeColor=primary?Color.White:Green,Padding=new Padding(8,3,8,3),Margin=new Padding(0,2,8,2),Cursor=Cursors.Hand};
        button.FlatAppearance.BorderColor=Color.FromArgb(193,207,190); return button;
    }
    private static void Add(TableLayoutPanel table,Control control,int height)
    {
        int row=table.RowCount++; table.RowStyles.Add(new RowStyle(SizeType.Absolute,height)); control.Dock=DockStyle.Fill; table.Controls.Add(control,0,row);
    }
    private async Task CheckBoard(bool explicitCheck)
    {
        if(closing||busy||probing) return;
        probing=true; check.Enabled=false;
        try
        {
            BoardInfo info=await Task.Run(()=>BoardClient.Probe());
            if(closing) return;
            boardStatus.Text="● 已连接  /  "+info.Version+"  /  "+info.Serial; boardStatus.ForeColor=Green;
            if(explicitCheck) { message.Text="开发板已就绪，可以拍照或选择图片进行识别。"; message.ForeColor=Green; }
        }
        catch(Exception e)
        {
            if(closing) return;
            boardStatus.Text="○ 开发板未就绪  /  连接 USB&POWER 后可重新检查"; boardStatus.ForeColor=Color.FromArgb(145,85,38);
            if(explicitCheck) ShowError(e.Message);
        }
        finally { probing=false; if(!closing) check.Enabled=!busy; }
    }
    private void SwitchMode(bool showCamera)
    {
        cameraMode=showCamera; camera.Visible=showCamera; picture.Visible=!showCamera;
        photoMode.Text=showCamera?"查看食材图片":"打开摄像头";
        sourceTitle.Text=showCamera?"01  拍摄食材图片":"01  获取食材图片";
        if(showCamera) camera.Open(); else camera.HidePreview();
    }
    private static Bitmap ReadImage(string path)
    {
        string ext=Path.GetExtension(path).ToLowerInvariant();
        if(!new[]{".jpg",".jpeg",".png",".webp"}.Contains(ext)) throw new IOException("请选择 JPG、PNG 或 WebP 图片。");
        long size=new FileInfo(path).Length;
        if(size<=0||size>10*1024*1024) throw new IOException("图片不能为空，且不得超过 10 MB。");
        if(ext==".webp")
        {
            string temp=Path.Combine(Path.GetTempPath(),"oven-decode-"+Guid.NewGuid().ToString("N")+".png");
            try
            {
                string runtime=AppRuntime.Prepare();
                var info=new ProcessStartInfo(Path.Combine(runtime,"python.exe"),"decode_image.py \""+path+"\" \""+temp+"\"") {WorkingDirectory=runtime,UseShellExecute=false,CreateNoWindow=true};
                using(var p=Process.Start(info)) { if(!p.WaitForExit(20000)) {p.Kill();throw new IOException("图片解码超时。");} if(p.ExitCode!=0) throw new IOException("无法读取这张图片。"); }
                using(var decoded=Image.FromFile(temp)) return new Bitmap(decoded);
            }
            finally { if(File.Exists(temp)) File.Delete(temp); }
        }
        using(var decoded=Image.FromFile(path))
        {
            if(decoded.Width>16000||decoded.Height>16000||(long)decoded.Width*decoded.Height>60000000) throw new IOException("图片分辨率过大，请先缩小图片。");
            try
            {
                if(decoded.PropertyIdList.Contains(274))
                {
                    int orientation=BitConverter.ToUInt16(decoded.GetPropertyItem(274).Value,0);
                    RotateFlipType[] types={RotateFlipType.RotateNoneFlipNone,RotateFlipType.RotateNoneFlipNone,RotateFlipType.RotateNoneFlipX,RotateFlipType.Rotate180FlipNone,RotateFlipType.Rotate180FlipX,RotateFlipType.Rotate90FlipX,RotateFlipType.Rotate90FlipNone,RotateFlipType.Rotate270FlipX,RotateFlipType.Rotate270FlipNone};
                    if(orientation>=1&&orientation<=8) decoded.RotateFlip(types[orientation]);
                }
            } catch(ArgumentException) { }
            return new Bitmap(decoded);
        }
    }
    private void LoadPicture(string path)
    {
        if(busy) return;
        try { var next=ReadImage(path); SwitchMode(false); SetImage(next,Path.GetFileName(path)+"  ·  "+next.Width+" × "+next.Height,false); }
        catch(Exception e) { ShowError("无法打开图片："+e.Message); }
    }
    private void SetImage(Image next,string info,bool captured)
    {
        var old=image; image=next; picture.Image=next; if(old!=null) old.Dispose();
        sourceInfo.Text=info; result=null; save.Enabled=false; resultName.Text="等待识别"; resultMeta.Text=next==null?"先获取一张食材图片":"图片已就绪"; scoreRows.Controls.Clear();
        if(tilePreview.Image!=null) { tilePreview.Image.Dispose(); tilePreview.Image=null; }
        ingredient.SelectedIndex=0; custom.Clear(); weight.Clear(); state.SelectedIndex=0;
        identify.Enabled=clear.Enabled=next!=null&&!busy; UpdateConfirm();
        message.Text=captured?"已抓拍，正在发送到开发板…":"图片已就绪，点击「识别当前图片」。"; message.ForeColor=Muted;
    }
    private async Task CapturePhoto(byte[] jpeg)
    {
        if(busy||closing) return;
        using(var bytes=new MemoryStream(jpeg)) using(var frame=Image.FromStream(bytes)) SetImage(new Bitmap(frame),"摄像头抓拍  ·  "+DateTime.Now.ToString("HH:mm:ss")+"  ·  "+frame.Width+" × "+frame.Height,true);
        await Identify();
    }
    private async Task Identify()
    {
        if(busy||image==null||closing) return;
        busy=true; camera.Recognizing=true; SetBusy(true);
        result=null; save.Enabled=false; scoreRows.Controls.Clear(); resultName.Text="正在识别…"; resultMeta.Text="由开发板模型计算";
        if(tilePreview.Image!=null) tilePreview.Image.Dispose();
        var tile=AppRuntime.Tile(image); tilePreview.Image=tile; byte[] pixels=AppRuntime.Pixels(tile);
        int edit=edits; message.Text="图片已送出，正在等待开发板返回结果。"; message.ForeColor=Muted;
        try
        {
            BoardResult recognized=await Task.Run(()=>BoardClient.Classify(pixels));
            if(closing) return;
            result=recognized; RenderResult(recognized); save.Enabled=true;
            boardStatus.Text="● 已连接  /  "+result.version+"  /  "+result.serial; boardStatus.ForeColor=Green;
            if(edit==edits&&ingredient.SelectedIndex==0) ingredient.SelectedItem=result.candidates[0].label;
            message.Text="识别完成。核对右侧食材后，即可确认信息。"; message.ForeColor=Green;
        }
        catch(Exception e)
        {
            if(closing) return;
            resultName.Text="识别未完成"; resultMeta.Text="重新连接后可重试，也可手动填写"; boardStatus.Text="○ 开发板需检查  /  点击「检查连接」查看状态"; boardStatus.ForeColor=Color.FromArgb(145,85,38); ShowError(e.Message);
        }
        finally
        {
            busy=false; if(!closing) {camera.Recognizing=false; SetBusy(false); UpdateConfirm();}
        }
    }
    private void RenderResult(BoardResult value)
    {
        resultName.Text=value.candidates[0].label;
        resultMeta.Text=value.version+"  ·  "+(value.milliseconds/1000).ToString("0.00")+" 秒\n输入 224 × 224 · RGB";
        foreach(Control control in scoreRows.Controls.Cast<Control>().ToArray()) control.Dispose();
        scoreRows.Controls.Clear(); scoreRows.RowStyles.Clear(); scoreRows.RowCount=0;
        foreach(var candidate in value.candidates.Take(3))
        {
            var row=new ScoreRow(candidate.label,candidate.probability) {Dock=DockStyle.Fill,Margin=Padding.Empty}; Add(scoreRows,row,35);
        }
    }
    private void SetBusy(bool active)
    {
        identify.Enabled=!active&&image!=null; identify.Text=active?"正在等待开发板…":"识别当前图片  →";
        pick.Enabled=photoMode.Enabled=check.Enabled=!active; clear.Enabled=!active&&image!=null;
    }
    private void ShowError(string text) { message.ForeColor=Color.Firebrick; message.Text=text.Replace("\r","").Replace("\n"," "); errors.SetToolTip(message,text); }
    private void UpdateConfirm()
    {
        int grams; string value=weight.Text.Trim(); bool valid=value.Length==0||(Int32.TryParse(value,out grams)&&grams>=1&&grams<=50000);
        weightError.Text=valid?"选填；允许 1–50000 克":"请输入 1–50000 之间的整数"; weightError.ForeColor=valid?Muted:Color.Firebrick;
        confirm.Enabled=image!=null&&!busy&&ingredient.SelectedIndex>0&&(!custom.Visible||custom.Text.Trim().Length>0)&&valid;
        draft.Text="确认食材信息后，在这里查看准备摘要。"; draft.ForeColor=Muted;
    }
    protected override void OnFormClosed(FormClosedEventArgs e)
    {
        closing=true; poll.Stop(); poll.Dispose(); errors.Dispose(); camera.Dispose();
        if(image!=null) {picture.Image=null;image.Dispose();image=null;}
        if(tilePreview.Image!=null) {tilePreview.Image.Dispose();tilePreview.Image=null;}
        base.OnFormClosed(e);
    }
    private sealed class ScoreRow : Control
    {
        private readonly string label; private readonly double probability;
        internal ScoreRow(string name,double p) { label=name; probability=p; DoubleBuffered=true; Font=new Font("Microsoft YaHei UI",10); }
        protected override void OnPaint(PaintEventArgs e)
        {
            base.OnPaint(e); var bounds=ClientRectangle;
            TextRenderer.DrawText(e.Graphics,label,Font,new Rectangle(0,0,bounds.Width-65,24),Color.FromArgb(58,67,59),TextFormatFlags.Left|TextFormatFlags.VerticalCenter);
            TextRenderer.DrawText(e.Graphics,(probability*100).ToString("0.0")+"%",Font,new Rectangle(bounds.Width-65,0,65,24),Green,TextFormatFlags.Right|TextFormatFlags.VerticalCenter);
            using(var track=new SolidBrush(Color.FromArgb(232,237,229))) e.Graphics.FillRectangle(track,0,27,bounds.Width,4);
            using(var fill=new SolidBrush(Green)) e.Graphics.FillRectangle(fill,0,27,(int)(bounds.Width*probability),4);
        }
    }
}
