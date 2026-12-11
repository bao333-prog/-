using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using System.Web.Script.Serialization;

internal sealed class BoardStudio : Form
{
    private static readonly Color Paper = StudioVisuals.Paper;
    private static readonly Color Ink = StudioVisuals.Ink;
    private static readonly Color Muted = StudioVisuals.Muted;

    private readonly BoardSettings settings = BoardSettings.Load();
    private readonly CameraPanel camera;
    private readonly StudioTabs sources = new StudioTabs("图像来源");
    private readonly StudioTabs tools = new StudioTabs("工作区");
    private readonly PictureBox image = Preview();
    private readonly PictureBox thumbnail = Preview();
    private readonly Label boardStatus = TextLabel("正在检查开发板…", 10, true);
    private readonly Label resultName = TextLabel("等待识别", 24, true);
    private readonly Label resultDetail = TextLabel("拍照或打开一张食材图片。", 10, false);
    private readonly Label timing = TextLabel("", 10, false);
    private readonly Label leadScore = TextLabel("", 24, true);
    private readonly Label feedback = TextLabel("请选择图片，或打开摄像头。", 10, false);
    private readonly Label folderText = TextLabel("", 9, false);
    private readonly CandidateChart scores = new CandidateChart { Height = 109, Width = 285, Visible = false };
    private readonly Label batchHint = TextLabel("", 9, false);
    private readonly ComboBox label = Pick(BoardClient.Labels, 145);
    private readonly ComboBox initial = Pick(new[] { "未填写", "常温", "冷藏", "冷冻" }, 90);
    private readonly NumericUpDown weight = Number(0, 50000, 0, 72);
    private readonly ComboBox burstLabel = Pick(BoardClient.Labels, 108);
    private readonly NumericUpDown count = Number(2, 20, 6, 47);
    private readonly NumericUpDown interval = Number(1, 30, 2, 47);
    private readonly ListBox queue = new ListBox { Dock = DockStyle.Fill, IntegralHeight = false, DrawMode = DrawMode.OwnerDrawFixed, ItemHeight = 53, BorderStyle = BorderStyle.None };
    private readonly ComboBox editLabel = Pick(BoardClient.Labels, 108);
    private readonly Button check = new StudioButton("检查连接", StudioButtonStyle.Quiet);
    private readonly Button identify = ActionButton("识别当前照片", true);
    private readonly Button save = ActionButton("确认并保存照片", true);
    private readonly Button saveBoardResult = ActionButton("保存结果 JSON");
    private readonly Button startBurst = ActionButton("开始连拍", true);
    private readonly Button stopBurst = ActionButton("停止");
    private readonly Button drop = new StudioButton("移除选中", StudioButtonStyle.Destructive);
    private readonly Button saveBatch = ActionButton("保存这一批", true);
    private readonly Button openPhoto = new StudioButton("打开图片", StudioButtonStyle.Secondary, StudioIcon.Photo);
    private readonly StudioButton fullScreen = new StudioButton("全屏演示", StudioButtonStyle.Quiet, StudioIcon.Expand);
    private readonly ToolTip hints = new ToolTip { AutoPopDelay = 6500 };
    private readonly Panel resultArt = new Panel { Size = new Size(290, 54), BackColor = StudioVisuals.Tint, Visible = false };
    private readonly Panel meter = new Panel { Height = 5, Dock = DockStyle.Fill, BackColor = StudioVisuals.Tint, Margin = new Padding(3, 2, 3, 5) };
    private readonly Label burstStatus = TextLabel("可设置张数和间隔", 9, false);
    private readonly FlowLayoutPanel recentPhotos = new FlowLayoutPanel { Dock = DockStyle.Fill, WrapContents = false, AutoScroll = true };
    private readonly Button recentStats = new StudioButton("待保存 0   ·   已保存 0", StudioButtonStyle.Quiet);
    private readonly Dictionary<BoardSample, Bitmap> thumbnails = new Dictionary<BoardSample, Bitmap>();
    private readonly Dictionary<string, int> savedCounts = new Dictionary<string, int>();
    private readonly List<BoardSample> recentSingles = new List<BoardSample>();
    private readonly Stopwatch burstWait = new Stopwatch();
    private readonly Timer motion = new Timer { Interval = 80 };
    private TableLayoutPanel page;
    private TableLayoutPanel gallery;
    private int burstTarget, burstTaken, celebrationTicks;
    private bool fullScreenActive;
    private FormWindowState normalState;
    private Rectangle normalBounds;
    private readonly Timer burst = new Timer();
    private readonly Timer connection = new Timer { Interval = 6000 };

    private BoardInfo board;
    private BoardSample current;
    private string diagnostic = "等待首次连接检查。";
    private string session = NewBatch();
    private byte[] lastBurstFrame;
    private int burstRemaining;
    private string runningBatch;
    private bool busy, probing, selecting, closing;

    [STAThread]
    private static int Main(string[] args)
    {
        try {
            AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
            if (args.Length == 3 && args[0] == "--preprocess") {
                using (var original = BoardImage.ReadImage(args[1]))
                using (var tile = AppRuntime.Tile(original)) File.WriteAllBytes(args[2], AppRuntime.Pixels(tile));
                return 0;
            }
            if (args.Length == 3 && args[0] == "--check") {
                File.WriteAllText(args[2], new JavaScriptSerializer().Serialize(BoardClient.Classify(File.ReadAllBytes(args[1]))));
                return 0;
            }
            if (args.Length == 2 && args[0] == "--runtime-check") {
                File.WriteAllText(args[1], AppRuntime.Prepare()); return 0;
            }
            if (args.Length != 0) return 2;
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new BoardStudio());
            return 0;
        } catch (Exception ex) {
            if (args.Length > 1) File.WriteAllText(args[args.Length-1] + ".error.txt", ex.Message);
            else MessageBox.Show(ex.Message, "箱见 · 板端识别");
            return 1;
        }
    }

    internal BoardStudio()
    {
        Text = "箱见 2.1.1 · 开发板识别";
        Font = new Font("Microsoft YaHei UI", 10);
        AutoScaleDimensions = new SizeF(96, 96);
        AutoScaleMode = AutoScaleMode.Dpi;
        BackColor = Paper; ForeColor = Ink;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(1240, 780);
        MinimumSize = new Size(870, 630);
        camera = new CameraPanel(AppRuntime.Prepare) {
            Dock = DockStyle.Fill, PreferredDevice = settings.camera, AdjustFrame = settings.Adjust, IsBoardConnected = () => board != null
        };
        BuildLayout();
        initial.SelectedIndex = 0;
        BindActions();
        RefreshActions();
        Shown += async delegate {
            var area = Screen.FromControl(this).WorkingArea;
            MinimumSize = new Size(Math.Min(MinimumSize.Width, area.Width), Math.Min(MinimumSize.Height, area.Height));
            int width = Math.Min(Width, area.Width), height = Math.Min(Height, area.Height);
            Bounds = new Rectangle(Math.Max(area.Left, Math.Min(Left, area.Right - width)),
                Math.Max(area.Top, Math.Min(Top, area.Bottom - height)), width, height);
            camera.Watch();
            connection.Start();
            await CheckBoard();
        };
    }

    private void BuildLayout()
    {
        page = Vertical(4);
        page.Dock = DockStyle.Fill;
        page.Padding = new Padding(19, 11, 19, 10);
        page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        page.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        page.RowStyles.Add(new RowStyle(SizeType.Absolute, 135));
        page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        Controls.Add(page);
        var diagnostics = new StudioButton("连接详情", StudioButtonStyle.Quiet);
        diagnostics.Click += delegate { ShowDiagnostic(); };
        var title = TextLabel("箱见", 31, true);
        var edition = TextLabel("OVEN STUDIO   /   开发板识别", 9, true);
        edition.ForeColor = StudioVisuals.Blue;
        var brand = Vertical(2);
        brand.AutoSize = true;
        brand.Controls.Add(title, 0, 0);
        brand.Controls.Add(edition, 0, 1);
        var header = new TableLayoutPanel { ColumnCount = 3, AutoSize = true, Dock = DockStyle.Fill, Margin = new Padding(0, 0, 0, 9) };
        header.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        header.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        boardStatus.AutoSize = false;
        boardStatus.Dock = DockStyle.Fill;
        boardStatus.Height = 35;
        boardStatus.TextAlign = ContentAlignment.MiddleRight;
        boardStatus.AutoEllipsis = true;
        header.Controls.Add(brand, 0, 0);
        header.Controls.Add(boardStatus, 1, 0);
        var headerActions = Row(check, diagnostics, fullScreen);
        headerActions.Anchor = AnchorStyles.Right;
        header.Controls.Add(headerActions, 2, 0);
        page.Controls.Add(header, 0, 0);

        var main = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 1, Margin = Padding.Empty };
        main.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 60));
        main.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 40));
        main.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        page.Controls.Add(main, 0, 1);
        var cameraArea = Vertical(2);
        cameraArea.Dock = DockStyle.Fill;
        cameraArea.Margin = new Padding(0, 0, 12, 0);
        cameraArea.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        cameraArea.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        sources.Margin = Padding.Empty;
        var cameraTab = sources.AddPage("摄像头");
        cameraTab.Controls.Add(camera);
        var fileTab = sources.AddPage("当前照片");
        fileTab.Controls.Add(image);
        image.Paint += (s, e) => StudioVisuals.EmptyPreview(image, e.Graphics, "打开或拖入一张食材照片", board != null);
        cameraArea.Controls.Add(sources, 0, 0);
        cameraArea.Controls.Add(Row(openPhoto, identify), 0, 1);
        main.Controls.Add(cameraArea, 0, 0);

        var demo = PanelFor("识别工作台");
        leadScore.ForeColor = StudioVisuals.Blue;
        var headline = Row(resultName, leadScore);
        headline.WrapContents = true;
        demo.Controls.Add(headline);
        demo.Controls.Add(resultDetail);
        demo.Controls.Add(timing);
        timing.Visible = false;
        resultArt.Paint += delegate(object sender, PaintEventArgs e) {
            var art = resultArt.ClientRectangle;
            if (celebrationTicks > 0) art.Offset(0, (int)(Math.Sin(celebrationTicks * 0.45) * 4));
            StudioVisuals.Oven(e.Graphics, art, board != null, celebrationTicks > 0);
        };
        demo.Controls.Add(scores);
        demo.Controls.Add(TextLabel("确认食材", 13, true));
        demo.Controls.Add(Row(TextLabel("食材", 10, false), label));
        demo.Controls.Add(Row(TextLabel("状态", 10, false), initial, TextLabel("重量 g", 10, false), weight));
        demo.Controls.Add(Row(save, saveBoardResult));
        demo.Controls.Add(resultArt);
        demo.SizeChanged += delegate {
            int innerWidth = Math.Max(100, demo.ClientSize.Width - demo.Padding.Horizontal - SystemInformation.VerticalScrollBarWidth - 10);
            scores.Width = innerWidth;
            resultArt.Width = innerWidth;
            resultDetail.MaximumSize = new Size(innerWidth, 0);
            timing.MaximumSize = new Size(innerWidth, 0);
            headline.MaximumSize = new Size(innerWidth, 0);
        };

        var samples = tools.AddPage("照片采集");
        var capturePage = Vertical(7);
        capturePage.Dock = DockStyle.Fill; capturePage.Padding = new Padding(8);
        capturePage.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        capturePage.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        capturePage.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        capturePage.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        capturePage.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        capturePage.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        capturePage.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        samples.Controls.Add(capturePage);
        var one = ActionButton("单拍");
        one.Click += async delegate { await Guard(SingleSample); };
        var newBatch = ActionButton("新批次");
        newBatch.Click += delegate {
            if (busy || burst.Enabled) return;
            session = NewBatch();
            feedback.Text = "新的单拍拍摄批次已开始。";
        };
        var captureInputs = Row(TextLabel("食材", 10, false), burstLabel, TextLabel("张数", 9, false), count, TextLabel("间隔 秒", 9, false), interval);
        var captureActions = Row(one, startBurst, stopBurst, newBatch);
        capturePage.Controls.Add(captureInputs, 0, 0);
        capturePage.Controls.Add(captureActions, 0, 1);
        capturePage.Controls.Add(burstStatus, 0, 2);
        capturePage.Controls.Add(meter, 0, 3);
        meter.Paint += delegate(object sender, PaintEventArgs e) {
            if (burstTarget == 0) return;
            int width = meter.Width * burstTaken / burstTarget;
            using (var fill = new SolidBrush(StudioVisuals.Blue))
                e.Graphics.FillRectangle(fill, 0, 0, width, meter.Height);
        };

        var inspector = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 1 };
        inspector.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 47));
        inspector.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 53));
        inspector.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        inspector.Controls.Add(queue, 0, 0); inspector.Controls.Add(thumbnail, 1, 0);
        capturePage.Controls.Add(inspector, 0, 4);
        queue.DrawItem += DrawSample;
        queue.SelectedIndexChanged += delegate {
            var selected = SelectedSample();
            selecting = true;
            try {
                editLabel.SelectedItem = selected == null ? null : selected.Label;
                if (selected == null) ReplaceImage(thumbnail, null);
                else {
                    try { ReplaceImage(thumbnail, selected.Thumbnail()); }
                    catch { ReplaceImage(thumbnail, null); }
                }
            } finally { selecting = false; }
            RefreshActions();
        };
        editLabel.SelectedIndexChanged += delegate {
            var selected = SelectedSample();
            if (selecting || selected == null || selected.Saved || editLabel.SelectedIndex < 0) return;
            selected.Label = editLabel.Text;
            int index = queue.SelectedIndex;
            queue.Invalidate(queue.GetItemRectangle(index));
            RefreshGallery();
        };
        var clearSaved = ActionButton("清空已保存");
        clearSaved.Click += delegate {
            if (busy || burst.Enabled) return;
            for (int i = queue.Items.Count - 1; i >= 0; i--)
                if (((SampleRow)queue.Items[i]).Sample.Saved) queue.Items.RemoveAt(i);
            RefreshGallery();
            RefreshActions();
        };
        var batchFooter = Vertical(2);
        batchFooter.AutoSize = true;
        batchFooter.Dock = DockStyle.Fill;
        batchFooter.Controls.Add(Row(TextLabel("修正标签", 10, false), editLabel, drop), 0, 0);
        batchFooter.Controls.Add(Row(saveBatch, clearSaved), 0, 1);
        capturePage.Controls.Add(batchFooter, 0, 5);
        capturePage.Controls.Add(batchHint, 0, 6);

        var setup = PanelFor("设备设置");
        setup.Controls.Add(TextLabel("摄像头画面", 13, true));
        var brightness = Number(-75, 75, settings.brightness, 72);
        var contrast = Number(25, 200, settings.contrast, 72);
        var exposure = Number(-3, 3, settings.exposure, 72);
        exposure.DecimalPlaces = 1; exposure.Increment = 0.1m;
        setup.Controls.Add(Row(TextLabel("亮度", 10, false), brightness, TextLabel("对比度 %", 10, false), contrast));
        setup.Controls.Add(Row(TextLabel("曝光补偿 EV", 10, false), exposure));
        var apply = ActionButton("应用到摄像头", true);
        apply.Click += async delegate { await Guard(() => {
            if (burst.Enabled) throw new InvalidOperationException("请先停止连拍。");
            settings.brightness = (int)brightness.Value; settings.contrast = (int)contrast.Value; settings.exposure = exposure.Value;
            settings.Save(); feedback.Text = "拍摄参数已应用。"; return Task.FromResult(0);
        }); };
        var restore = ActionButton("恢复默认");
        restore.Click += delegate { brightness.Value = 0; contrast.Value = 100; exposure.Value = 0; };
        setup.Controls.Add(Row(apply, restore));
        setup.Controls.Add(TextLabel("保存与导出", 13, true));
        folderText.MaximumSize = new Size(385, 0);
        folderText.Text = settings.folder;
        setup.Controls.Add(folderText);
        var location = ActionButton("更改目录");
        location.Click += delegate {
            using (var picker = new FolderBrowserDialog { Description = "选择已确认样本的保存目录", SelectedPath = settings.folder }) {
                if (picker.ShowDialog(this) != DialogResult.OK) return;
                settings.folder = picker.SelectedPath; folderText.Text = settings.folder;
                try { settings.Save(); feedback.Text = "样本保存目录已更新。"; }
                catch (Exception ex) { ReportError(ex); }
            }
        };
        var export = ActionButton("导出训练样本 ZIP", true);
        export.Click += async delegate { await Guard(ExportSamples); };
        setup.Controls.Add(Row(location, export));

        tools.Margin = Padding.Empty;
        main.Controls.Add(tools, 1, 0);
        gallery = Vertical(2);
        gallery.Dock = DockStyle.Fill;
        gallery.Margin = new Padding(0, 3, 0, 0);
        gallery.BackColor = Color.White;
        gallery.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        gallery.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        var browse = ActionButton("查看全部");
        browse.Click += delegate { tools.SelectedIndex = 1; queue.Focus(); };
        gallery.Controls.Add(Row(TextLabel("最近照片", 13, true), recentStats, browse), 0, 0);
        gallery.Controls.Add(recentPhotos, 0, 1);
        page.Controls.Add(gallery, 0, 2);
        feedback.AutoEllipsis = true;
        feedback.Dock = DockStyle.Fill;
        page.Controls.Add(feedback, 0, 3);
        hints.SetToolTip(check, "重新检查 USB 连接和板内模型版本。");
        hints.SetToolTip(diagnostics, "查看并复制开发板连接详情。");
        hints.SetToolTip(openPhoto, "选择 JPG、PNG 或 WebP，也可把一张图片拖进窗口。");
        hints.SetToolTip(identify, "用开发板重新识别当前照片。");
        hints.SetToolTip(save, "按确认的食材名称保存图片和标签 JSON。");
        hints.SetToolTip(startBurst, "先选择食材，程序会按间隔拍摄，供你逐张确认。");
        hints.SetToolTip(export, "将保存目录中已确认的照片和标签打包。");
        hints.SetToolTip(weight, "重量为 0 时不会写入。");
        hints.SetToolTip(fullScreen, "F11 切换全屏。按 Esc 退出全屏。");
        recentStats.Click += delegate {
            MessageBox.Show(this, SampleStatistics(), "本次采集统计", MessageBoxButtons.OK, MessageBoxIcon.Information);
        };
        Action resizeColumns = delegate {
            int width = main.ClientSize.Width;
            if (width == 0) return;
            int controlsWidth = Math.Max(captureInputs.GetPreferredSize(Size.Empty).Width,
                captureActions.GetPreferredSize(Size.Empty).Width);
            int rightWidth = controlsWidth + capturePage.Padding.Horizontal + 23;
            float right = Math.Max(40, Math.Min(55, 100f * rightWidth / width));
            main.ColumnStyles[0].Width = 100 - right;
            main.ColumnStyles[1].Width = right;
        };
        main.SizeChanged += (s, e) => resizeColumns();
        Shown += (s, e) => resizeColumns();
        ClientSizeChanged += delegate { ResizeGallery(); };
        ResizeGallery();
        RefreshGallery();
    }

    private void BindActions()
    {
        fullScreen.Click += delegate { ToggleFullScreen(); };
        motion.Tick += delegate {
            if (celebrationTicks > 0) {
                celebrationTicks--;
                resultArt.Visible = celebrationTicks > 0;
                resultArt.Invalidate();
            }
            UpdateBurstMeter();
            if (celebrationTicks == 0 && !burst.Enabled) motion.Stop();
        };
        check.Click += async delegate { await CheckBoard(); };
        connection.Tick += async delegate { if (board != null) await CheckBoard(); };
        camera.PhotoCaptured = frame => Guard(() => CaptureDemo(frame));
        camera.DeviceSelected += delegate(string id) {
            settings.camera = id;
            try { settings.Save(); } catch (Exception ex) { ReportError(ex); }
        };
        openPhoto.Click += async delegate {
            using (var dialog = new OpenFileDialog { Filter = "食材图片|*.jpg;*.jpeg;*.png;*.webp" })
                if (dialog.ShowDialog(this) == DialogResult.OK) await Guard(() => LoadDemo(dialog.FileName));
        };
        foreach (var control in new Control[] { this, image }) {
            control.AllowDrop = true;
            control.DragEnter += (sender,args) => {
                if (!busy && !burst.Enabled && args.Data.GetDataPresent(DataFormats.FileDrop)) args.Effect = DragDropEffects.Copy;
            };
            control.DragDrop += async (sender,args) => {
                var paths = args.Data.GetData(DataFormats.FileDrop) as string[];
                if (paths != null && paths.Length == 1) await Guard(() => LoadDemo(paths[0]));
                else feedback.Text = "请拖入一张照片。";
            };
        }
        identify.Click += async delegate { await Guard(() => Identify(Stopwatch.StartNew())); };
        label.SelectedIndexChanged += (s,e) => RefreshActions();
        save.Click += async delegate { await Guard(SaveCurrent); };
        saveBoardResult.Click += async delegate { await Guard(ExportResult); };
        startBurst.Click += async delegate {
            if (burstLabel.SelectedIndex < 0) { feedback.Text = "连拍前请选择食材。"; return; }
            if (camera.CurrentFrame == null) { feedback.Text = "请先打开摄像头，等预览出现后再连拍。"; return; }
            if (queue.Items.Count + count.Value > 20) { feedback.Text = "采集列表最多 20 张。请先保存或移除已有照片。"; return; }
            runningBatch = NewBatch();
            burstTarget = burstRemaining = (int)count.Value;
            burstTaken = 0;
            lastBurstFrame = null;
            burst.Interval = (int)interval.Value * 1000;
            burstLabel.Enabled = count.Enabled = interval.Enabled = false;
            burst.Start();
            motion.Start();
            UpdateBurstMeter();
            await Guard(BurstShot);
        };
        burst.Tick += async delegate { await Guard(BurstShot); };
        stopBurst.Click += delegate { EndBurst("连拍已停止，照片可逐张确认。"); };
        drop.Click += delegate {
            int index = queue.SelectedIndex;
            if (index >= 0) queue.Items.RemoveAt(index);
            RefreshGallery();
            RefreshActions();
        };
        saveBatch.Click += async delegate { await Guard(SaveBatch); };
        FormClosing += delegate(object sender, FormClosingEventArgs args) {
            if (busy) { args.Cancel = true; feedback.Text = "正在处理照片，请稍候。"; return; }
            if (queue.Items.Cast<SampleRow>().Any(x => !x.Sample.Saved) &&
                MessageBox.Show(this, "采集列表中还有未保存照片。关闭窗口？", "未保存照片", MessageBoxButtons.YesNo) != DialogResult.Yes) {
                args.Cancel = true; return;
            }
            closing = true; burst.Stop(); connection.Stop();
        };
        FormClosed += delegate {
            burst.Dispose(); connection.Dispose(); motion.Dispose(); hints.Dispose();
            ReplaceImage(image,null); ReplaceImage(thumbnail,null);
            foreach (var item in thumbnails.Values) item.Dispose();
        };
    }

    protected override bool ProcessCmdKey(ref Message message, Keys key)
    {
        if (key == Keys.F11 || (key == Keys.Escape && fullScreenActive)) {
            ToggleFullScreen();
            return true;
        }
        return base.ProcessCmdKey(ref message, key);
    }

    private void ToggleFullScreen()
    {
        if (!fullScreenActive) {
            normalBounds = WindowState == FormWindowState.Normal ? Bounds : RestoreBounds;
            normalState = WindowState;
            var screen = Screen.FromControl(this);
            WindowState = FormWindowState.Normal;
            FormBorderStyle = FormBorderStyle.None;
            Bounds = screen.Bounds;
        } else {
            FormBorderStyle = FormBorderStyle.Sizable;
            Bounds = normalBounds;
            WindowState = normalState;
        }
        fullScreenActive = !fullScreenActive;
        fullScreen.Text = fullScreenActive ? "退出全屏" : "全屏演示";
        fullScreen.Icon = fullScreenActive ? StudioIcon.Shrink : StudioIcon.Expand;
        ResizeGallery();
    }

    private void ResizeGallery()
    {
        float scale = Font.Height / 17f;
        bool compact = ClientSize.Height < 680 * scale;
        gallery.Visible = !fullScreenActive;
        recentPhotos.Visible = !compact;
        page.RowStyles[2].Height = fullScreenActive ? 0 : (compact ? 46 : 135) * scale;
    }

    private async Task Guard(Func<Task> action)
    {
        if (busy) return;
        busy = true; RefreshActions();
        try { await action(); }
        catch (Exception ex) { ReportError(ex); }
        finally { busy = false; if (!closing) RefreshActions(); }
    }

    private async Task CheckBoard()
    {
        if (busy || probing || burst.Enabled || closing) return;
        probing = true;
        bool previouslyConnected = board != null;
        if (!previouslyConnected) boardStatus.Text = "正在检查开发板…";
        RefreshActions();
        try {
            var connected = await Task.Run(() => BoardClient.Probe());
            if (closing) return;
            board = connected;
            diagnostic = connected.Identity + Environment.NewLine + "ADB 设备 " + connected.Serial;
            SetDeviceStatus("已连接  ·  " + connected.Version, "Luckfox Pico Ultra  ·  " + connected.Version, true);
        } catch (Exception ex) {
            if (closing) return;
            board = null;
            diagnostic = ex.Message;
            SetDeviceError(ex.Message);
            if (previouslyConnected) feedback.Text = "连接发生变化。重新连接后可识别，照片仍可人工标注。";
        } finally {
            probing = false;
            if (!closing) RefreshActions();
        }
    }

    private void SetDeviceError(string details)
    {
        int end = details.IndexOfAny(new[] { '。', '，', '\r', '\n' });
        string title = end > 0 ? details.Substring(0, end) : details;
        SetDeviceStatus(title.Length > 21 ? "请检查开发板连接" : title, details, false);
    }

    private void SetDeviceStatus(string message, string details, bool connected)
    {
        boardStatus.ForeColor = connected ? Color.FromArgb(24, 105, 75) : Color.FromArgb(153, 56, 27);
        boardStatus.Text = "●  " + message;
        hints.SetToolTip(boardStatus, details);
        resultArt.Invalidate();
        image.Invalidate();
        camera.InvalidateEmptyPreview();
    }

    private static string ConnectionMessage(string message)
    {
        int newline = message.IndexOfAny(new[] { '\r', '\n' });
        string first = newline >= 0 ? message.Substring(0,newline) : message;
        return first.Length > 43 ? first.Substring(0,43) + "…" : first;
    }

    private async Task CaptureDemo(byte[] frame)
    {
        if (burst.Enabled) return;
        var watch = Stopwatch.StartNew();
        string device = camera.DeviceName; int index = camera.DeviceIndex;
        SetCurrent(await Task.Run(() => BoardSample.Camera(frame, session, device, index, settings)), false);
        await Identify(watch);
    }

    private async Task LoadDemo(string path)
    {
        if (burst.Enabled) throw new InvalidOperationException("请先停止连拍。");
        var watch = Stopwatch.StartNew();
        SetCurrent(await Task.Run(() => BoardSample.FilePhoto(path, NewBatch())), true);
        await Identify(watch);
    }

    private void SetCurrent(BoardSample photo, bool showPhotoTab)
    {
        var preview = photo.Thumbnail();
        current = photo;
        ReplaceImage(image, preview);
        if (showPhotoTab) sources.SelectedIndex = 1;
        tools.SelectedIndex = 0;
        label.SelectedIndex = -1; initial.SelectedIndex = 0; weight.Value = 0;
        resultName.Text = "照片已就绪";
        resultDetail.Text = photo.Source + "  ·  " + photo.Width + " × " + photo.Height;
        ClearResult();
    }

    private async Task Identify(Stopwatch watch)
    {
        if (current == null) return;
        if (probing || board == null) {
            feedback.Text = "照片已就绪。检查连接后可识别，也可直接选择标签保存。";
            return;
        }
        var sample = current;
        sample.Result = null; sample.TotalMilliseconds = null; ClearResult();
        resultName.Text = "开发板推理中…"; camera.Recognizing = true;
        try {
            var result = await Task.Run(() => BoardClient.Classify(sample.Pixels));
            sample.Result = result; sample.TotalMilliseconds = watch.Elapsed.TotalMilliseconds;
            RenderResult(sample);
            Celebrate(false);
            if (label.SelectedIndex < 0) label.SelectedItem = result.candidates[0].label;
            feedback.Text = "请核对食材后，确认保存样本。";
        } catch (Exception ex) {
            board = null; diagnostic = ex.Message;
            SetDeviceError(ex.Message);
            resultName.Text = "识别未完成";
            resultDetail.Text = "可检查连接后重试，或手动标注。";
            ReportError(ex);
        } finally { camera.Recognizing = false; }
    }

    private void ClearResult()
    {
        leadScore.Text = "";
        timing.Visible = false;
        scores.Visible = false;
        scores.UpdateCandidates(null);
        celebrationTicks = 0;
        resultArt.Visible = false;
        resultArt.Invalidate();
    }

    private void RenderResult(BoardSample sample)
    {
        var result = sample.Result;
        resultName.Text = result.candidates[0].label;
        leadScore.Text = result.candidates[0].probability.ToString("P1");
        resultDetail.Text = result.version;
        timing.Text = "板端命令  " + Duration(result.boardCommandMilliseconds) + "   ·   全程  " + Duration(sample.TotalMilliseconds.Value);
        timing.Visible = true;
        scores.UpdateCandidates(result.candidates.Take(3).ToArray());
        scores.Visible = true;
        resultArt.Visible = false;
    }

    private static string Duration(double milliseconds)
    {
        return milliseconds < 1000 ? milliseconds.ToString("0") + " ms" : (milliseconds / 1000).ToString("0.00") + " 秒";
    }

    private void Celebrate(bool saved)
    {
        celebrationTicks = saved ? 14 : 8;
        resultArt.Visible = true;
        resultArt.Invalidate();
        motion.Start();
    }

    private async Task SingleSample()
    {
        if (burst.Enabled) return;
        if (queue.Items.Count >= 20) throw new InvalidOperationException("采集列表已满，请保存或移除已有照片。");
        if (burstLabel.SelectedIndex < 0) throw new InvalidOperationException("单拍前请选择食材。");
        var frame = camera.CurrentFrame;
        if (frame == null) throw new InvalidOperationException("请打开摄像头，等预览出现后再拍。");
        await AddSample(frame, session, burstLabel.Text);
        feedback.Text = "已加入待确认列表。";
    }

    private async Task BurstShot()
    {
        if (!burst.Enabled || burstRemaining <= 0) return;
        var frame = camera.CurrentFrame;
        if (frame == null || ReferenceEquals(frame,lastBurstFrame)) { EndBurst("未收到新画面，连拍已停止。"); return; }
        lastBurstFrame = frame;
        try {
            await AddSample(frame,runningBatch,burstLabel.Text);
            burstTaken++;
            burstRemaining--;
            if (burstRemaining == 0) EndBurst("连拍完成，请检查照片和标签。");
            else {
                burst.Stop();
                burstWait.Restart();
                burst.Start();
                motion.Start();
                UpdateBurstMeter();
            }
        } catch { EndBurst("连拍已停止。"); throw; }
    }

    private async Task AddSample(byte[] frame, string batch, string food)
    {
        int index = camera.DeviceIndex; string device = camera.DeviceName;
        var sample = await Task.Run(() => BoardSample.Camera(frame,batch,device,index,settings));
        sample.Label = food;
        bool first = queue.SelectedIndex < 0;
        queue.Items.Add(new SampleRow(sample));
        if (first) queue.SelectedIndex = 0;
        RefreshGallery();
    }

    private void EndBurst(string message)
    {
        burst.Stop(); burstRemaining = 0;
        burstLabel.Enabled = count.Enabled = interval.Enabled = true;
        feedback.Text = message;
        UpdateBurstMeter();
        RefreshActions();
    }

    private void UpdateBurstMeter()
    {
        if (burstTarget == 0) return;
        double seconds = Math.Max(0, (burst.Interval - burstWait.ElapsedMilliseconds) / 1000.0);
        string suffix = burst.Enabled ? "   ·   下一张 " + seconds.ToString("0.0") + " 秒"
            : burstRemaining > 0 ? "   ·   拍摄中" : burstTaken == burstTarget ? "   ·   完成" : "   ·   已停止";
        burstStatus.Text = "连拍 " + burstTaken + " / " + burstTarget + suffix;
        meter.Invalidate();
    }

    private async Task SaveCurrent()
    {
        var sample = current;
        if (sample == null || sample.Saved || label.SelectedIndex < 0) return;
        sample.Label = label.Text;
        sample.Weight = weight.Value == 0 ? (int?)null : (int)weight.Value;
        sample.State = initial.SelectedIndex > 0 ? initial.Text : null;
        string root = settings.folder;
        await Task.Run(() => BoardSamples.Save(root, sample));
        sample.Saved = true;
        CountSaved(sample);
        recentSingles.Insert(0, sample);
        if (recentSingles.Count > 6) recentSingles.RemoveAt(6);
        RefreshGallery();
        Celebrate(true);
        feedback.Text = "已确认并保存  ·  " + sample.Label;
    }

    private async Task SaveBatch()
    {
        var pending = queue.Items.Cast<SampleRow>().Where(row => !row.Sample.Saved).ToArray();
        if (pending.Length == 0 || burst.Enabled) return;
        string root = settings.folder;
        string[] labels = pending.Select(r=>r.Sample.Label).Distinct().ToArray();
        if (MessageBox.Show(this, "确认保存 " + pending.Length + " 张照片？标签为 " + String.Join("、", labels) + "。", "确认样本", MessageBoxButtons.YesNo) != DialogResult.Yes) return;
        int selected = queue.SelectedIndex;
        foreach (var row in pending) {
            var sample = row.Sample;
            await Task.Run(() => BoardSamples.Save(root,sample));
            sample.Saved = true;
            CountSaved(sample);
            queue.Invalidate();
            RefreshGallery();
        }
        if (selected >= 0) queue.SelectedIndex = selected;
        Celebrate(true);
        feedback.Text = "本批已保存 " + pending.Length + " 张。";
    }

    private async Task ExportSamples()
    {
        using (var picker = new SaveFileDialog { Filter = "训练样本 ZIP|*.zip", FileName = "箱见-板端采集.zip" }) {
            if (picker.ShowDialog(this) != DialogResult.OK) return;
            string root = settings.folder; string target = picker.FileName;
            int exported = await Task.Run(() => BoardSamples.Export(root,target));
            feedback.Text = "已导出 " + exported + " 张已确认照片。";
        }
    }

    private Task ExportResult()
    {
        if (current == null || current.Result == null) return Task.FromResult(0);
        using (var picker = new SaveFileDialog { Filter = "识别结果 JSON|*.json", FileName = "箱见-板端识别.json" })
            if (picker.ShowDialog(this) == DialogResult.OK) {
                var data = new { source = current.Source, width = current.Width, height = current.Height, confirmed_food = label.Text,
                    board_result = current.Result, end_to_end_ms = current.TotalMilliseconds };
                BoardSamples.WriteAtomic(picker.FileName, Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(data)));
                feedback.Text = "已保存本次识别结果。";
            }
        return Task.FromResult(0);
    }

    private void ShowDiagnostic()
    {
        using (var dialog = new Form { Text = "开发板连接详情", Width = 580, Height = 315, StartPosition = FormStartPosition.CenterParent }) {
            var text = new TextBox { Dock = DockStyle.Fill, Text = diagnostic, Multiline = true, ReadOnly = true, ScrollBars = ScrollBars.Vertical };
            var copy = ActionButton("复制详情"); copy.Dock = DockStyle.Bottom;
            copy.Click += delegate { try { Clipboard.SetText(text.Text); } catch (Exception ex) { ReportError(ex); } };
            dialog.Controls.Add(text); dialog.Controls.Add(copy); dialog.ShowDialog(this);
        }
    }

    private void ReportError(Exception ex)
    {
        feedback.Text = ConnectionMessage(ex.Message);
        if (ex.Message.Length > 43) {
            feedback.Text += "  点击连接详情查看完整信息。";
            diagnostic = ex.Message;
        }
    }

    private void CountSaved(BoardSample sample)
    {
        int saved;
        savedCounts.TryGetValue(sample.Label, out saved);
        savedCounts[sample.Label] = saved + 1;
    }

    private string SampleStatistics()
    {
        var pending = queue.Items.Cast<SampleRow>().Where(row => !row.Sample.Saved)
            .GroupBy(row => row.Sample.Label).ToDictionary(group => group.Key, group => group.Count());
        var lines = new List<string>();
        foreach (string food in BoardClient.Labels) {
            int saved, unsaved;
            savedCounts.TryGetValue(food, out saved);
            pending.TryGetValue(food, out unsaved);
            if (saved + unsaved > 0) lines.Add(food + "    待保存 " + unsaved + "    已保存 " + saved);
        }
        return lines.Count == 0 ? "本次打开程序后还没有采集照片。" : String.Join(Environment.NewLine, lines);
    }

    private Bitmap SmallPreview(BoardSample sample)
    {
        Bitmap small;
        if (!thumbnails.TryGetValue(sample, out small)) {
            using (var source = sample.Thumbnail()) {
                double ratio = Math.Min(192.0 / source.Width, 108.0 / source.Height);
                small = new Bitmap(source, Math.Max(1, (int)(source.Width * ratio)), Math.Max(1, (int)(source.Height * ratio)));
            }
            thumbnails.Add(sample, small);
        }
        return small;
    }

    private void DrawSample(object sender, DrawItemEventArgs e)
    {
        if (e.Index < 0) return;
        var row = (SampleRow)queue.Items[e.Index];
        bool selected = (e.State & DrawItemState.Selected) != 0;
        var area = e.Bounds;
        using (var fill = new SolidBrush(selected ? StudioVisuals.Tint : Color.White))
            e.Graphics.FillRectangle(fill, area);
        int thumbWidth = Math.Min(area.Height + 4, area.Width / 2);
        if (thumbWidth > 6) {
            var thumb = SmallPreview(row.Sample);
            var tile = new Rectangle(area.X + 3, area.Y + 3, thumbWidth, area.Height - 6);
            using (var fill = new SolidBrush(StudioVisuals.Night)) e.Graphics.FillRectangle(fill, tile);
            float ratio = Math.Min((float)tile.Width / thumb.Width, (float)tile.Height / thumb.Height);
            int width = (int)(thumb.Width * ratio), height = (int)(thumb.Height * ratio);
            e.Graphics.DrawImage(thumb, tile.X + (tile.Width - width) / 2, tile.Y + (tile.Height - height) / 2, width, height);
        }
        var text = new Rectangle(area.X + thumbWidth + 10, area.Y, Math.Max(1, area.Width - thumbWidth - 12), area.Height / 2);
        TextRenderer.DrawText(e.Graphics, row.Sample.Label, Font, text, Ink, TextFormatFlags.EndEllipsis | TextFormatFlags.Bottom);
        text.Y += text.Height;
        TextRenderer.DrawText(e.Graphics, row.Sample.Saved ? "已保存" : "待保存", Font, text,
            row.Sample.Saved ? Muted : StudioVisuals.Blue, TextFormatFlags.EndEllipsis);
        if (selected) e.DrawFocusRectangle();
    }

    private void RefreshGallery()
    {
        var queued = queue.Items.Cast<SampleRow>().Select(row => row.Sample).ToArray();
        var active = new HashSet<BoardSample>(queued.Concat(recentSingles));
        recentPhotos.SuspendLayout();
        try {
            while (recentPhotos.Controls.Count > 0) recentPhotos.Controls[0].Dispose();
            foreach (var old in thumbnails.Keys.Where(sample => !active.Contains(sample)).ToArray()) {
                thumbnails[old].Dispose();
                thumbnails.Remove(old);
            }
            float scale = Font.Height / 18f;
            foreach (var sample in active.OrderByDescending(item => item.Captured).Take(6)) {
                var card = new StudioButton(sample.Label, StudioButtonStyle.Photo);
                card.AutoSize = false;
                card.Size = new Size((int)(117 * scale), (int)(76 * scale));
                var preview = SmallPreview(sample);
                float ratio = Math.Min(94 * scale / preview.Width, 47 * scale / preview.Height);
                card.Image = new Bitmap(preview, Math.Max(1, (int)(preview.Width * ratio)), Math.Max(1, (int)(preview.Height * ratio)));
                card.ImageAlign = ContentAlignment.TopCenter;
                card.TextImageRelation = TextImageRelation.ImageAboveText;
                var cardImage = card.Image;
                card.Disposed += delegate { cardImage.Dispose(); };
                card.AccessibleName = sample.Label + (sample.Saved ? "，已保存" : "，待保存");
                hints.SetToolTip(card, card.AccessibleName);
                card.Click += delegate {
                    int index = Array.IndexOf(queue.Items.Cast<SampleRow>().Select(row => row.Sample).ToArray(), sample);
                    if (index >= 0) {
                        tools.SelectedIndex = 1;
                        queue.SelectedIndex = index;
                    } else if (!busy && !burst.Enabled) {
                        SetCurrent(sample, true);
                        label.SelectedItem = sample.Label;
                        if (sample.Result != null) RenderResult(sample);
                        RefreshActions();
                    }
                };
                recentPhotos.Controls.Add(card);
            }
            if (active.Count == 0)
                recentPhotos.Controls.Add(TextLabel("拍照采集后，缩略图会出现在这里。", 10, false));
            recentStats.Text = "待保存 " + queued.Count(sample => !sample.Saved) + "   ·   已保存 " + savedCounts.Values.Sum() + "   ›";
            hints.SetToolTip(recentStats, SampleStatistics());
        } finally { recentPhotos.ResumeLayout(); }
    }

    private void RefreshActions()
    {
        bool running = burst.Enabled;
        check.Enabled = !busy && !probing && !running;
        openPhoto.Enabled = !busy && !running;
        camera.CaptureAllowed = !busy && !running;
        identify.Enabled = !busy && !probing && !running && board != null && current != null;
        save.Enabled = !busy && !running && current != null && !current.Saved && label.SelectedIndex >= 0;
        saveBoardResult.Enabled = !busy && !running && current != null && current.Result != null;
        startBurst.Enabled = !busy && !running;
        stopBurst.Enabled = running && !busy;
        drop.Enabled = !busy && !running && queue.SelectedIndex >= 0;
        var selected = SelectedSample();
        editLabel.Enabled = !busy && !running && selected != null && !selected.Saved;
        int remaining = queue.Items.Cast<SampleRow>().Count(r => !r.Sample.Saved);
        saveBatch.Enabled = !busy && !running && remaining > 0;
        batchHint.Text = "列表 " + queue.Items.Count + " 张  ·  待保存 " + remaining + " 张";
    }

    private BoardSample SelectedSample() { var row = queue.SelectedItem as SampleRow; return row == null ? null : row.Sample; }
    private static string NewBatch() { return "board-" + Guid.NewGuid().ToString("N"); }

    private static void ReplaceImage(PictureBox box, Image next)
    {
        var previous = box.Image; box.Image = next;
        if (previous != null) previous.Dispose();
    }

    private FlowLayoutPanel PanelFor(string title)
    {
        var tab = tools.AddPage(title);
        var flow = new FlowLayoutPanel { Dock = DockStyle.Fill, AutoScroll = true, FlowDirection = FlowDirection.TopDown, WrapContents = false, Padding = new Padding(11) };
        tab.Controls.Add(flow);
        return flow;
    }

    private static TableLayoutPanel Vertical(int rows) { return new TableLayoutPanel { ColumnCount = 1, RowCount = rows }; }
    private static FlowLayoutPanel Row(params Control[] items)
    {
        var row = new FlowLayoutPanel { AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, WrapContents = false, Margin = new Padding(0,3,0,3) };
        row.Controls.AddRange(items); return row;
    }

    private static Label TextLabel(string text, int size, bool bold)
    {
        return new Label { Text = text, AutoSize = true, ForeColor = bold ? Ink : Muted, Margin = new Padding(3,5,4,5),
            Font = new Font("Microsoft YaHei UI",size,bold ? FontStyle.Bold : FontStyle.Regular) };
    }

    private static PictureBox Preview()
    {
        return new PictureBox { Dock = DockStyle.Fill, BackColor = StudioVisuals.Night, SizeMode = PictureBoxSizeMode.Zoom };
    }

    private static Button ActionButton(string text, bool primary = false)
    {
        return new StudioButton(text, primary ? StudioButtonStyle.Primary : StudioButtonStyle.Secondary);
    }

    private static ComboBox Pick(string[] options, int width)
    {
        var box = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, FlatStyle = FlatStyle.Flat,
            BackColor = Color.FromArgb(243, 245, 251), Width = width, MaxDropDownItems = 14 };
        box.Items.AddRange(options); return box;
    }

    private static NumericUpDown Number(decimal min, decimal max, decimal value, int width)
    {
        return new NumericUpDown { Minimum = min, Maximum = max, Value = Math.Min(max,Math.Max(min,value)), Width = width };
    }

    private sealed class SampleRow
    {
        internal readonly BoardSample Sample;
        internal SampleRow(BoardSample sample) { Sample = sample; }
        public override string ToString()
        {
            return Sample.Label + (Sample.Saved ? "  已保存" : "  待保存");
        }
    }
}
