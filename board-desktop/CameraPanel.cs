using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

internal sealed class CameraPanel : UserControl
{
	private readonly PictureBox preview = new PictureBox
	{
		Dock = DockStyle.Fill,
		SizeMode = PictureBoxSizeMode.Zoom,
		BackColor = StudioVisuals.Night
	};

	private readonly ComboBox devices = new ComboBox
	{
		DropDownStyle = ComboBoxStyle.DropDownList,
		FlatStyle = FlatStyle.Flat,
		BackColor = Color.FromArgb(243, 245, 251),
		Margin = new Padding(4, 9, 6, 3),
		Width = 170
	};

	private readonly Button toggle = new StudioButton("打开摄像头");

	private readonly Button capture = new StudioButton("拍照并识别", StudioButtonStyle.Primary, StudioIcon.Camera) { Enabled = false };

	private readonly Label status = new Label
	{
		Dock = DockStyle.Fill,
		TextAlign = ContentAlignment.MiddleLeft
	};

	private readonly System.Windows.Forms.Timer refresh = new System.Windows.Forms.Timer
	{
		Interval = 60
	};

	private readonly System.Windows.Forms.Timer deviceRefresh = new System.Windows.Forms.Timer
	{
		Interval = 1000
	};

	private readonly Func<int, ProcessStartInfo> startInfo;

	private readonly Func<List<CameraDevice>> getDevices;

	private List<CameraDevice> knownDevices;

	private string preferredDevice;

	private bool wantsPreview;

	private CancellationTokenSource session;

	private byte[] pendingFrame;

	private byte[] displayedFrame;

	private bool restart;

	private readonly Stopwatch frameWait = new Stopwatch();

	internal Func<byte[], Task> PhotoCaptured { get; set; }

	internal bool Recognizing { get; set; }

	internal bool CaptureAllowed { get; set; }

	internal string PreferredDevice { get { return preferredDevice; } set { preferredDevice = value; } }

	internal event Action<string> DeviceSelected;

	internal Func<Image, Bitmap> AdjustFrame { get; set; }
	internal Func<bool> IsBoardConnected { get; set; }

	internal void InvalidateEmptyPreview()
	{
		if (preview.Image == null) preview.Invalidate();
	}

	internal string DeviceName { get { return devices.Text; } }

	internal int DeviceIndex { get { return devices.SelectedIndex; } }

	internal byte[] CurrentFrame {
		get { return session != null && !session.IsCancellationRequested && frameWait.ElapsedMilliseconds < 1800 ? displayedFrame : null; }
	}

	internal CameraPanel(Func<string> prepareRuntime)
		: this(delegate(int index)
		{
			string text = prepareRuntime();
			return new ProcessStartInfo(Path.Combine(text, "python.exe"), "camera_worker.py " + index.ToString(CultureInfo.InvariantCulture))
			{
				WorkingDirectory = text
			};
		}, CameraDevices.GetDevices)
	{
	}

	internal CameraPanel(Func<int, ProcessStartInfo> startInfo, Func<List<CameraDevice>> getDevices)
	{
		this.startInfo = startInfo;
		this.getDevices = getDevices;
		status.ForeColor = StudioVisuals.Muted;
		status.AutoEllipsis = true;
		preview.Paint += (sender, e) => StudioVisuals.EmptyPreview(preview, e.Graphics,
			"打开摄像头开始预览", IsBoardConnected != null && IsBoardConnected());
		CaptureAllowed = true;
		TableLayoutPanel tableLayoutPanel = new TableLayoutPanel
		{
			Dock = DockStyle.Fill,
			Padding = new Padding(0),
			ColumnCount = 1,
			RowCount = 3
		};
		tableLayoutPanel.RowStyles.Add(new RowStyle(SizeType.Percent, 100f));
		tableLayoutPanel.RowStyles.Add(new RowStyle(SizeType.Absolute, 36f));
		tableLayoutPanel.RowStyles.Add(new RowStyle(SizeType.AutoSize));
		base.Controls.Add(tableLayoutPanel);
		tableLayoutPanel.Controls.Add(preview, 0, 0);
		tableLayoutPanel.Controls.Add(status, 0, 1);
		FlowLayoutPanel flowLayoutPanel = new FlowLayoutPanel
		{
			Dock = DockStyle.Fill,
			AutoSize = true,
			AutoSizeMode = AutoSizeMode.GrowAndShrink
		};
		flowLayoutPanel.Controls.AddRange(new Control[3] { devices, toggle, capture });
		tableLayoutPanel.Controls.Add(flowLayoutPanel, 0, 2);
		refresh.Tick += RefreshFrame;
		System.Windows.Forms.Timer timer = deviceRefresh;
		EventHandler value = delegate
		{
			RefreshDevices();
		};
		timer.Tick += value;
		toggle.Click += delegate
		{
			wantsPreview = session == null;
			if (wantsPreview)
			{
				StartCamera();
			}
			else
			{
				StopSession("预览已停止。");
			}
		};
		devices.SelectionChangeCommitted += delegate
		{
			CameraDevice cameraDevice = devices.SelectedItem as CameraDevice;
			if (cameraDevice != null)
			{
				preferredDevice = cameraDevice.Id;
				if (DeviceSelected != null) DeviceSelected(preferredDevice);
				if (wantsPreview)
				{
					RestartCamera();
				}
			}
		};
		capture.Click += async delegate
		{
			var frame = CurrentFrame;
			if (frame != null && !Recognizing && CaptureAllowed && PhotoCaptured != null)
			{
				capture.Enabled = false;
				await PhotoCaptured(frame);
			}
		};
	}

	internal void Watch()
	{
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
		List<CameraDevice> list = getDevices();
		if (list == null)
		{
			if (knownDevices == null)
			{
				status.Text = "正在查找摄像头…";
			}
			return;
		}
		CameraDevice previous = devices.SelectedItem as CameraDevice;
		int selectedIndex = devices.SelectedIndex;
		if (knownDevices != null && list.Select((CameraDevice device) => Tuple.Create(device.Id, device.Name)).SequenceEqual(knownDevices.Select((CameraDevice device) => Tuple.Create(device.Id, device.Name))))
		{
			return;
		}
		bool flag = knownDevices == null;
		knownDevices = list;
		int num = list.FindIndex((CameraDevice device) => device.Id == preferredDevice);
		if (num < 0 && previous != null)
		{
			num = list.FindIndex((CameraDevice device) => device.Id == previous.Id);
		}
		if (num < 0)
		{
			num = list.FindIndex((CameraDevice device) => device.Name.IndexOf("icspring", StringComparison.OrdinalIgnoreCase) >= 0);
		}
		if (num < 0)
		{
			num = list.FindIndex((CameraDevice device) => device.Name.IndexOf("IR Camera", StringComparison.OrdinalIgnoreCase) < 0 && !device.Name.Contains("红外"));
		}
		if (num < 0 && list.Count > 0)
		{
			num = 0;
		}
		devices.BeginUpdate();
		try
		{
			devices.Items.Clear();
			devices.Items.AddRange(list.ToArray());
			devices.SelectedIndex = num;
		}
		finally
		{
			devices.EndUpdate();
		}
		devices.Enabled = num >= 0;
		if (num < 0)
		{
			StopSession("未检测到摄像头。接入后将自动更新。");
			return;
		}
		if (preferredDevice == null)
		{
			preferredDevice = list[num].Id;
		}
		toggle.Enabled = session == null || !session.IsCancellationRequested;
		if (wantsPreview && (session == null || flag || selectedIndex != num || previous == null || previous.Id != list[num].Id))
		{
			RestartCamera();
		}
		else if (!wantsPreview && (selectedIndex < 0 || flag))
		{
			status.Text = "已检测到摄像头。点击「打开摄像头」开始预览。";
		}
	}

	private void StopSession(string message)
	{
		restart = false;
		if (session != null)
		{
			session.Cancel();
		}
		ClearFrame();
		toggle.Enabled = session == null && devices.SelectedIndex >= 0;
		status.Text = message;
	}

	private void RestartCamera()
	{
		StopSession("正在切换摄像头…");
		if (session == null)
		{
			StartCamera();
		}
		else
		{
			restart = true;
		}
	}

	private async void StartCamera()
	{
		if (!wantsPreview || devices.SelectedIndex < 0)
		{
			return;
		}
		restart = false;
		toggle.Enabled = true;
		CancellationTokenSource current = new CancellationTokenSource();
		try
		{
			session = current;
			toggle.Text = "停止预览";
			status.Text = "正在打开摄像头…";
			int index = devices.SelectedIndex;
			frameWait.Restart();
			refresh.Start();
			try
			{
				try
				{
					int exit = await Task.Run(() => ReadFrames(index, current.Token));
					if (!current.IsCancellationRequested && !base.IsDisposed && !base.Disposing)
					{
						status.Text = ((exit == 2) ? "无法打开此摄像头。请检查连接、Windows 摄像头权限，或切换设备。" : "摄像头预览已中断，可以重新打开。");
					}
				}
				catch (Exception)
				{
					if (!current.IsCancellationRequested && !base.IsDisposed && !base.Disposing)
					{
						status.Text = "摄像头预览无法启动，请重新打开。";
					}
				}
			}
			finally
			{
				session = null;
				if (!base.IsDisposed && !base.Disposing)
				{
					refresh.Stop();
					ClearFrame();
					toggle.Text = "打开摄像头";
					toggle.Enabled = devices.SelectedIndex >= 0;
				}
			}
		}
		finally
		{
			if (current != null)
			{
				((IDisposable)current).Dispose();
			}
		}
		if (restart && wantsPreview && !base.IsDisposed && !base.Disposing && base.Visible)
		{
			StartCamera();
		}
	}

	private int ReadFrames(int index, CancellationToken token)
	{
		ProcessStartInfo processStartInfo = startInfo(index);
		if (token.IsCancellationRequested)
		{
			return 0;
		}
		processStartInfo.UseShellExecute = false;
		processStartInfo.CreateNoWindow = true;
		processStartInfo.RedirectStandardOutput = true;
		processStartInfo.RedirectStandardError = true;
		Process process = Process.Start(processStartInfo);
		try
		{
			using (token.Register(delegate
			{
				StopProcess(process);
			}))
			{
				Task<string> task = process.StandardError.ReadToEndAsync();
				using (BinaryReader binaryReader = new BinaryReader(process.StandardOutput.BaseStream))
				{
					try
					{
						while (!token.IsCancellationRequested)
						{
							int num = binaryReader.ReadInt32();
							if (num <= 0 || num > 10485760)
							{
								throw new InvalidDataException("Invalid camera frame length.");
							}
							byte[] array = binaryReader.ReadBytes(num);
							if (array.Length == num)
							{
								Interlocked.Exchange(ref pendingFrame, array);
								continue;
							}
							break;
						}
					}
					catch (EndOfStreamException)
					{
					}
					finally
					{
						if (!process.WaitForExit(1000))
						{
							StopProcess(process);
						}
					}
				}
				process.WaitForExit();
				task.GetAwaiter().GetResult();
				return process.ExitCode;
			}
		}
		finally
		{
			if (process != null)
			{
				((IDisposable)process).Dispose();
			}
		}
	}

	private static void StopProcess(Process process)
	{
		try
		{
			if (!process.HasExited)
			{
				process.Kill();
			}
		}
		catch (InvalidOperationException)
		{
		}
		catch (Win32Exception)
		{
		}
	}

	private void RefreshFrame(object sender, EventArgs e)
	{
		if (session == null || session.IsCancellationRequested)
		{
			return;
		}
		byte[] array = Interlocked.Exchange(ref pendingFrame, null);
		if (array == null)
		{
			if (!(frameWait.Elapsed < TimeSpan.FromSeconds(18.0)))
			{
				status.Text = "摄像头长时间没有画面。请检查权限、设备占用或切换设备。";
				capture.Enabled = false;
				session.Cancel();
			}
			return;
		}
		using (MemoryStream stream = new MemoryStream(array))
		{
			using (Image original = Image.FromStream(stream))
			{
				Image image = preview.Image;
				preview.Image = AdjustFrame == null ? new Bitmap(original) : AdjustFrame(original);
				if (image != null)
				{
					image.Dispose();
				}
			}
		}
		displayedFrame = array;
		frameWait.Restart();
		capture.Enabled = !Recognizing && CaptureAllowed;
		status.Text = (Recognizing ? "正在识别照片，摄像头继续预览。" : "实时预览中。对准食材后即可拍照。");
	}

	private void ClearFrame()
	{
		Interlocked.Exchange(ref pendingFrame, null);
		displayedFrame = null;
		capture.Enabled = false;
		Image image = preview.Image;
		preview.Image = null;
		if (image != null)
		{
			image.Dispose();
		}
	}

	protected override void Dispose(bool disposing)
	{
		if (disposing && !base.IsDisposed)
		{
			restart = false;
			refresh.Stop();
			refresh.Dispose();
			deviceRefresh.Dispose();
			if (session != null)
			{
				session.Cancel();
			}
			Image image = preview.Image;
			base.Dispose(disposing);
			if (image != null)
			{
				image.Dispose();
			}
		}
		else
		{
			base.Dispose(disposing);
		}
	}
}
