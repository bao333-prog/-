using System;
using System.Diagnostics;
using System.Collections.Generic;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

internal sealed class CameraPanel : UserControl
{
    private readonly PictureBox preview = new PictureBox { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.FromArgb(32, 38, 34) };
    private readonly ComboBox devices = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = 235 };
    private readonly Button toggle = new Button { Text = "打开摄像头", AutoSize = true };
    private readonly Button capture = new Button { Text = "拍照并识别", AutoSize = true, Enabled = false };
    private readonly Label status = new Label { Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft };
    private readonly System.Windows.Forms.Timer refresh = new System.Windows.Forms.Timer { Interval = 60 };
    private readonly System.Windows.Forms.Timer deviceRefresh = new System.Windows.Forms.Timer { Interval = 1000 };
    private readonly Func<int, ProcessStartInfo> startInfo;
    private readonly Func<List<CameraDevice>> getDevices;
    private List<CameraDevice> knownDevices;
    private string preferredDevice;
    private bool wantsPreview;
    private CancellationTokenSource session;
    private byte[] pendingFrame;
    private byte[] displayedFrame;
    private bool restart;
    internal Func<byte[], Task> PhotoCaptured { get; set; }
    internal bool Recognizing { get; set; }
    private readonly Stopwatch frameWait = new Stopwatch();



    internal CameraPanel(Func<string> prepareRuntime)
        : this(index =>
        {
            string runtime = prepareRuntime();
            return new ProcessStartInfo(Path.Combine(runtime, "python.exe"),
                "camera_worker.py " + index.ToString(CultureInfo.InvariantCulture))
            { WorkingDirectory = runtime };
        }, CameraDevices.GetDevices)
    { }

    internal CameraPanel(Func<int, ProcessStartInfo> startInfo, Func<List<CameraDevice>> getDevices)
    {
        this.startInfo = startInfo;
        this.getDevices = getDevices;
        var layout = new TableLayoutPanel { Dock = DockStyle.Fill, Padding = new Padding(0), ColumnCount = 1, RowCount = 3 };
        layout.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 36));
        layout.RowStyles.Add(new RowStyle(SizeType.Absolute, 44));
        Controls.Add(layout);
        layout.Controls.Add(preview, 0, 0);
        layout.Controls.Add(status, 0, 1);
        var actions = new FlowLayoutPanel { Dock = DockStyle.Fill, WrapContents = false };
        actions.Controls.AddRange(new Control[] { devices, toggle, capture });
        layout.Controls.Add(actions, 0, 2);

        refresh.Tick += RefreshFrame;
        deviceRefresh.Tick += delegate { RefreshDevices(); };
        toggle.Click += delegate
        {
            wantsPreview = session == null;
            if (wantsPreview) StartCamera();
            else StopSession("预览已停止。");
        };
        devices.SelectionChangeCommitted += delegate
        {
            var selected = devices.SelectedItem as CameraDevice;
            if (selected == null) return;
            preferredDevice = selected.Id;
            if (wantsPreview) RestartCamera();
        };
        capture.Click += async delegate
        {
            if (displayedFrame == null || Recognizing || PhotoCaptured == null) return;
            capture.Enabled = false;
            capture.Text = "重拍并识别";
            await PhotoCaptured(displayedFrame);
        };
    }

    internal void Open()
    {
        wantsPreview = true;
        knownDevices = null;
        RefreshDevices();
        deviceRefresh.Start();
    }

    internal void HidePreview()
    {
        wantsPreview = false;
        deviceRefresh.Stop();
        StopSession("预览已停止。");
    }

    private void RefreshDevices()
    {
        var available = getDevices();
        if (available == null)
        {
            if (knownDevices == null) status.Text = "正在查找摄像头…";
            return;
        }

        var previous = devices.SelectedItem as CameraDevice;
        int previousIndex = devices.SelectedIndex;
        if (knownDevices != null && available.Select(device => Tuple.Create(device.Id, device.Name))
            .SequenceEqual(knownDevices.Select(device => Tuple.Create(device.Id, device.Name))))
            return;
        bool initial = knownDevices == null;
        knownDevices = available;

        int index = available.FindIndex(device => device.Id == preferredDevice);
        if (index < 0 && previous != null)
            index = available.FindIndex(device => device.Id == previous.Id);
        if (index < 0)
            index = available.FindIndex(device => device.Name.IndexOf("icspring", StringComparison.OrdinalIgnoreCase) >= 0);
        if (index < 0)
            index = available.FindIndex(device =>
                device.Name.IndexOf("IR Camera", StringComparison.OrdinalIgnoreCase) < 0 && !device.Name.Contains("红外"));
        if (index < 0 && available.Count > 0) index = 0;

        devices.BeginUpdate();
        try
        {
            devices.Items.Clear();
            devices.Items.AddRange(available.ToArray());
            devices.SelectedIndex = index;
        }
        finally { devices.EndUpdate(); }

        devices.Enabled = index >= 0;
        if (index < 0)
        {
            StopSession("未检测到摄像头。接入后将自动更新。");
            return;
        }

        if (preferredDevice == null) preferredDevice = available[index].Id;
        toggle.Enabled = session == null || !session.IsCancellationRequested;
        if (wantsPreview && (session == null || initial || previousIndex != index || previous == null
            || previous.Id != available[index].Id))
            RestartCamera();
        else if (!wantsPreview && (previousIndex < 0 || initial))
            status.Text = "已检测到摄像头。点击「打开摄像头」开始预览。";
    }

    private void StopSession(string message)
    {
        restart = false;
        if (session != null) session.Cancel();
        ClearFrame();
        toggle.Enabled = session == null && devices.SelectedIndex >= 0;
        status.Text = message;
    }

    private void RestartCamera()
    {
        StopSession("正在切换摄像头…");
        if (session == null) StartCamera();
        else restart = true;
    }

    private async void StartCamera()
    {
        if (!wantsPreview || devices.SelectedIndex < 0) return;
        restart = false;
        toggle.Enabled = true;

        using (var current = new CancellationTokenSource())
        {
            session = current;

            toggle.Text = "停止预览";
            status.Text = "正在打开摄像头…";
            int index = devices.SelectedIndex;
            frameWait.Restart();
            refresh.Start();
            try
            {
                int exit = await Task.Run(() => ReadFrames(index, current.Token));
                if (!current.IsCancellationRequested && !IsDisposed && !Disposing)
                    status.Text = exit == 2
                        ? "无法打开此摄像头。请检查连接、Windows 摄像头权限，或切换设备。"
                        : "摄像头预览已中断，可以重新打开。";
            }
            catch (Exception)
            {
                if (!current.IsCancellationRequested && !IsDisposed && !Disposing)
                    status.Text = "摄像头预览无法启动，请重新打开。";
            }
            finally
            {
                session = null;
                if (!IsDisposed && !Disposing)
                {
                    refresh.Stop();
                    ClearFrame();
                    toggle.Text = "打开摄像头";
                    toggle.Enabled = devices.SelectedIndex >= 0;

                }
            }
        }
        if (restart && wantsPreview && !IsDisposed && !Disposing && Visible) StartCamera();
    }

    private int ReadFrames(int index, CancellationToken token)
    {
        var settings = startInfo(index);
        if (token.IsCancellationRequested) return 0;
        settings.UseShellExecute = false;
        settings.CreateNoWindow = true;
        settings.RedirectStandardOutput = true;
        settings.RedirectStandardError = true;
        using (var process = Process.Start(settings))
        using (token.Register(() => StopProcess(process)))
        {
            var errors = process.StandardError.ReadToEndAsync();
            using (var reader = new BinaryReader(process.StandardOutput.BaseStream))
            {
                try
                {
                    while (!token.IsCancellationRequested)
                    {
                        int bytes = reader.ReadInt32();
                        if (bytes <= 0 || bytes > 10 * 1024 * 1024)
                            throw new InvalidDataException("Invalid camera frame length.");
                        byte[] frame = reader.ReadBytes(bytes);
                        if (frame.Length != bytes) break;
                        Interlocked.Exchange(ref pendingFrame, frame);
                    }
                }
                catch (EndOfStreamException) { }
                finally { if (!process.WaitForExit(1000)) StopProcess(process); }
            }
            process.WaitForExit();
            errors.GetAwaiter().GetResult();
            return process.ExitCode;
        }
    }

    private static void StopProcess(Process process)
    {
        try { if (!process.HasExited) process.Kill(); }
        catch (InvalidOperationException) { }
        catch (System.ComponentModel.Win32Exception) { }
    }

    private void RefreshFrame(object sender, EventArgs e)
    {
        if (session == null || session.IsCancellationRequested) return;
        byte[] frame = Interlocked.Exchange(ref pendingFrame, null);
        if (frame == null)
        {
            if (frameWait.Elapsed < TimeSpan.FromSeconds(18)) return;
            status.Text = "摄像头长时间没有画面。请检查权限、设备占用或切换设备。";
            capture.Enabled = false;
            session.Cancel();
            return;
        }

        using (var stream = new MemoryStream(frame))
        using (var image = Image.FromStream(stream))
        {
            var old = preview.Image;
            preview.Image = new Bitmap(image);
            if (old != null) old.Dispose();
        }
        displayedFrame = frame;
        frameWait.Restart();
        capture.Enabled = !Recognizing;
        status.Text = Recognizing ? "正在识别照片，摄像头继续预览。" : "实时预览中。对准食材后即可拍照。";
    }

    private void ClearFrame()
    {
        Interlocked.Exchange(ref pendingFrame, null);
        displayedFrame = null;
        capture.Enabled = false;
        var old = preview.Image;
        preview.Image = null;
        if (old != null) old.Dispose();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && !IsDisposed)
        {
            restart = false;
            refresh.Stop();
            refresh.Dispose();
            deviceRefresh.Dispose();
            if (session != null) session.Cancel();
            Image lastImage = preview.Image;
            base.Dispose(disposing);
            if (lastImage != null) lastImage.Dispose();
            return;
        }
        base.Dispose(disposing);
    }
}

