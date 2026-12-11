using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Windows.Forms;

internal enum StudioButtonStyle { Primary, Secondary, Quiet, Destructive, Segment, Photo }
internal enum StudioIcon { None, Camera, Photo, Expand, Shrink }

internal sealed class StudioButton : Button
{
    private readonly StudioButtonStyle style;
    private bool hovered, pressed, selected;
    private StudioIcon icon;

    internal StudioButton(string text, StudioButtonStyle style = StudioButtonStyle.Secondary, StudioIcon icon = StudioIcon.None)
    {
        this.style = style;
        this.icon = icon;
        Text = text;
        AutoSize = true;
        AutoSizeMode = AutoSizeMode.GrowAndShrink;
        FlatStyle = FlatStyle.Flat;
        FlatAppearance.BorderSize = 0;
        UseVisualStyleBackColor = false;
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint |
            ControlStyles.OptimizedDoubleBuffer | ControlStyles.Opaque | ControlStyles.ResizeRedraw, true);
        SetStyle(ControlStyles.SupportsTransparentBackColor, false);
        Margin = new Padding(3);
        Cursor = Cursors.Hand;
    }

    internal bool Selected
    {
        set {
            if (selected == value) return;
            selected = value;
            AccessibleDescription = value ? "当前页" : null;
            Invalidate();
        }
    }

    internal StudioIcon Icon
    {
        set {
            if (icon == value) return;
            icon = value;
            Invalidate();
            if (Parent != null) Parent.PerformLayout();
        }
    }

    private int Unit(int value) { return Math.Max(1, (int)Math.Round(value * Font.Height / 17f)); }

    public override Size GetPreferredSize(Size proposedSize)
    {
        var text = TextRenderer.MeasureText(Text, Font, Size.Empty, TextFormatFlags.SingleLine | TextFormatFlags.NoPadding);
        int iconSpace = icon == StudioIcon.None ? 0 : Unit(21);
        int width = Math.Max(Unit(58), text.Width + Unit(24) + iconSpace);
        return new Size(width, Math.Max(Unit(style == StudioButtonStyle.Segment ? 32 : 36), text.Height + Unit(12)));
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var graphics = e.Graphics;
        // Clear the full button without asking WinForms to replay the parent and its siblings.
        var surface = Parent == null ? BackColor : Parent.BackColor;
        using (var background = new SolidBrush(surface)) graphics.FillRectangle(background, ClientRectangle);
        graphics.SmoothingMode = SmoothingMode.AntiAlias;
        if (Width < 5 || Height < 5) return;
        var bounds = new RectangleF(1, 1, Width - 3, Height - 3);
        Color fill, ink, border;
        GetColors(surface, out fill, out ink, out border);
        using (var path = StudioVisuals.Rounded(bounds, Unit(style == StudioButtonStyle.Segment ? 11 : 12)))
        using (var background = new SolidBrush(fill))
        using (var outline = new Pen(border)) {
            graphics.FillPath(background, path);
            if (border.A > 0) graphics.DrawPath(outline, path);
            if (Focused && ShowFocusCues) {
                var inset = RectangleF.Inflate(bounds, -2, -2);
                using (var focus = StudioVisuals.Rounded(inset, Unit(9)))
                using (var ring = new Pen(Enabled && style == StudioButtonStyle.Primary ? ink : StudioVisuals.Blue, Unit(2)))
                    graphics.DrawPath(ring, focus);
            }
        }
        DrawContent(graphics, ink);
    }

    private void GetColors(Color surface, out Color fill, out Color ink, out Color border)
    {
        border = Color.Transparent;
        if (SystemInformation.HighContrast) {
            fill = selected || pressed || (Enabled && style == StudioButtonStyle.Primary) ? SystemColors.Highlight : SystemColors.Window;
            ink = !Enabled ? SystemColors.GrayText : fill == SystemColors.Highlight ? SystemColors.HighlightText : SystemColors.WindowText;
            border = SystemColors.WindowText;
            return;
        }
        ink = StudioVisuals.Ink;
        if (!Enabled) {
            fill = Color.FromArgb(239, 239, 243);
            ink = Color.FromArgb(111, 114, 132);
            return;
        }
        switch (style) {
            case StudioButtonStyle.Primary:
                fill = pressed ? Color.FromArgb(20, 39, 166) : hovered ? Color.FromArgb(29, 56, 219) : StudioVisuals.Blue;
                ink = Color.White;
                break;
            case StudioButtonStyle.Segment:
                fill = selected ? Color.White : pressed ? Color.FromArgb(214, 222, 246) : hovered ? Color.FromArgb(227, 232, 245) : surface;
                if (selected) {
                    ink = Color.FromArgb(31, 59, 200);
                    border = Color.FromArgb(210, 217, 234);
                }
                break;
            case StudioButtonStyle.Quiet:
                fill = pressed ? Color.FromArgb(220, 226, 245) : hovered ? Color.FromArgb(234, 237, 247) : surface;
                border = Color.FromArgb(218, 220, 229);
                break;
            case StudioButtonStyle.Destructive:
                fill = pressed ? Color.FromArgb(248, 213, 208) : hovered ? Color.FromArgb(254, 230, 226) : Color.FromArgb(255, 243, 240);
                ink = Color.FromArgb(156, 39, 39);
                break;
            case StudioButtonStyle.Photo:
                fill = pressed ? Color.FromArgb(214, 223, 253) : hovered ? StudioVisuals.Tint : Color.FromArgb(247, 248, 253);
                border = StudioVisuals.Line;
                break;
            default:
                fill = pressed ? Color.FromArgb(211, 220, 251) : hovered ? Color.FromArgb(225, 231, 255) : Color.FromArgb(239, 242, 252);
                ink = Color.FromArgb(37, 55, 117);
                break;
        }
    }

    private void DrawContent(Graphics graphics, Color ink)
    {
        var bounds = Rectangle.Inflate(ClientRectangle, -Unit(7), -1);
        if (style == StudioButtonStyle.Photo && Image != null) {
            int ratioHeight = Math.Min(Image.Height, Math.Max(1, bounds.Height - Font.Height - Unit(11)));
            int ratioWidth = Math.Min(bounds.Width, Math.Max(1, Image.Width * ratioHeight / Image.Height));
            int top = Unit(6);
            graphics.DrawImage(Image, (Width - ratioWidth) / 2, top, ratioWidth, ratioHeight);
            bounds.Y = top + ratioHeight + Unit(2);
            bounds.Height = Math.Max(1, Height - bounds.Y - Unit(5));
        } else if (icon != StudioIcon.None) {
            int size = Unit(16);
            int gap = Unit(5);
            int label = TextRenderer.MeasureText(Text, Font, Size.Empty, TextFormatFlags.SingleLine | TextFormatFlags.NoPadding).Width;
            int left = Math.Max(bounds.Left, (Width - label - size - gap) / 2);
            DrawIcon(graphics, new Rectangle(left, (Height - size) / 2, size, size), ink);
            bounds.Width = Math.Max(1, bounds.Right - left - size - gap);
            bounds.X = left + size + gap;
            bounds.Width = Math.Min(label + 2, bounds.Width);
        }
        graphics.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
        using (var brush = new SolidBrush(ink))
        using (var format = new StringFormat {
            Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center,
            FormatFlags = StringFormatFlags.NoWrap, Trimming = StringTrimming.EllipsisCharacter
        }) graphics.DrawString(Text, Font, brush, bounds, format);
    }

    private void DrawIcon(Graphics graphics, Rectangle bounds, Color ink)
    {
        var state = graphics.Save();
        try {
            graphics.TranslateTransform(bounds.X, bounds.Y);
            graphics.ScaleTransform(bounds.Width / 16f, bounds.Height / 16f);
            using (var pen = new Pen(ink, 1.35f) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round }) {
                if (icon == StudioIcon.Camera) {
                    graphics.DrawPolygon(pen, new[] { new Point(1, 5), new Point(4, 5), new Point(6, 3),
                        new Point(10, 3), new Point(12, 5), new Point(15, 5), new Point(15, 13), new Point(1, 13) });
                    graphics.DrawEllipse(pen, 6, 6, 4, 4);
                } else if (icon == StudioIcon.Photo) {
                    using (var frame = StudioVisuals.Rounded(new RectangleF(1, 2, 14, 12), 2)) graphics.DrawPath(pen, frame);
                    graphics.DrawLines(pen, new[] { new Point(3, 11), new Point(6, 7), new Point(9, 10), new Point(11, 8), new Point(13, 10) });
                    graphics.DrawEllipse(pen, 10, 4, 2, 2);
                } else {
                    int near = icon == StudioIcon.Expand ? 2 : 6;
                    int far = icon == StudioIcon.Expand ? 6 : 2;
                    var corner = new[] { new Point(near, far), new Point(near, near), new Point(far, near) };
                    for (int i = 0; i < 4; i++) {
                        graphics.DrawLines(pen, corner);
                        graphics.TranslateTransform(8, 8);
                        graphics.RotateTransform(90);
                        graphics.TranslateTransform(-8, -8);
                    }
                }
            }
        } finally { graphics.Restore(state); }
    }

    protected override void OnMouseEnter(EventArgs e) { base.OnMouseEnter(e); hovered = true; Invalidate(); }
    protected override void OnMouseLeave(EventArgs e) { base.OnMouseLeave(e); hovered = false; Invalidate(); }
    protected override void OnMouseMove(MouseEventArgs e)
    {
        base.OnMouseMove(e);
        bool inside = ClientRectangle.Contains(e.Location);
        if (hovered != inside) { hovered = inside; Invalidate(); }
    }
    protected override void OnMouseDown(MouseEventArgs e) { base.OnMouseDown(e); if (e.Button == MouseButtons.Left) { pressed = true; Invalidate(); } }
    protected override void OnMouseUp(MouseEventArgs e) { base.OnMouseUp(e); pressed = false; Invalidate(); }
    protected override void OnMouseCaptureChanged(EventArgs e) { base.OnMouseCaptureChanged(e); if (!Capture) { pressed = false; Invalidate(); } }
    protected override void OnKeyDown(KeyEventArgs e) { base.OnKeyDown(e); if (e.KeyCode == Keys.Space) { pressed = true; Invalidate(); } }
    protected override void OnKeyUp(KeyEventArgs e) { base.OnKeyUp(e); pressed = false; Invalidate(); }
    protected override void OnLostFocus(EventArgs e) { base.OnLostFocus(e); pressed = false; Invalidate(); }
    protected override void OnEnabledChanged(EventArgs e)
    {
        base.OnEnabledChanged(e);
        hovered = pressed = false;
        Cursor = Enabled ? Cursors.Hand : Cursors.Default;
        Invalidate();
    }
}

internal sealed class StudioTabs : TableLayoutPanel
{
    private readonly List<Panel> pages = new List<Panel>();
    private readonly List<StudioButton> buttons = new List<StudioButton>();
    private readonly FlowLayoutPanel selector = new SegmentTrack();
    private readonly Panel content = new Panel { Dock = DockStyle.Fill, BackColor = Color.White, Margin = Padding.Empty };
    private int selectedIndex = -1;

    internal StudioTabs(string name)
    {
        Dock = DockStyle.Fill;
        ColumnCount = 1;
        RowCount = 2;
        RowStyles.Add(new RowStyle(SizeType.AutoSize));
        RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        AccessibleName = name;
        selector.AccessibleRole = AccessibleRole.Grouping;
        selector.AccessibleName = name;
        Controls.Add(selector, 0, 0);
        Controls.Add(content, 0, 1);
    }

    internal int SelectedIndex
    {
        get { return selectedIndex; }
        set {
            if (value < 0 || value >= pages.Count) throw new ArgumentOutOfRangeException("value");
            if (selectedIndex == value) return;
            content.SuspendLayout();
            try {
                for (int i = 0; i < pages.Count; i++) {
                    pages[i].Visible = i == value;
                    buttons[i].Selected = i == value;
                    buttons[i].TabStop = i == value;
                }
                selectedIndex = value;
            } finally { content.ResumeLayout(); }
        }
    }

    internal Panel SelectedPage { get { return selectedIndex < 0 ? null : pages[selectedIndex]; } }

    internal Panel AddPage(string title)
    {
        int index = pages.Count;
        var panel = new Panel { Dock = DockStyle.Fill, BackColor = Color.White, Visible = false, AccessibleName = title };
        var button = new StudioButton(title, StudioButtonStyle.Segment) { Margin = Padding.Empty, TabStop = false };
        button.Click += delegate { SelectedIndex = index; };
        pages.Add(panel);
        buttons.Add(button);
        content.Controls.Add(panel);
        selector.Controls.Add(button);
        if (selectedIndex < 0) SelectedIndex = index;
        return panel;
    }

    protected override bool ProcessCmdKey(ref Message message, Keys key)
    {
        if (buttons.Count == 0) return base.ProcessCmdKey(ref message, key);
        bool fromSelector = selector.ContainsFocus;
        int direction = key == (Keys.Control | Keys.Tab) || (fromSelector && key == Keys.Right) ? 1 :
            key == (Keys.Control | Keys.Shift | Keys.Tab) || (fromSelector && key == Keys.Left) ? -1 : 0;
        if (direction == 0) return base.ProcessCmdKey(ref message, key);
        SelectedIndex = (SelectedIndex + direction + buttons.Count) % buttons.Count;
        buttons[SelectedIndex].Focus();
        return true;
    }

    private sealed class SegmentTrack : FlowLayoutPanel
    {
        internal SegmentTrack()
        {
            AutoSize = true;
            AutoSizeMode = AutoSizeMode.GrowAndShrink;
            Anchor = AnchorStyles.Left;
            WrapContents = false;
            Padding = new Padding(5);
            Margin = new Padding(0, 0, 0, 7);
            BackColor = Color.FromArgb(231, 234, 242);
            DoubleBuffered = true;
            SetStyle(ControlStyles.Opaque | ControlStyles.ResizeRedraw, true);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var surface = Parent == null ? SystemColors.Control : Parent.BackColor;
            using (var baseFill = new SolidBrush(surface)) e.Graphics.FillRectangle(baseFill, ClientRectangle);
            if (Width < 2 || Height < 2) return;
            e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
            using (var path = StudioVisuals.Rounded(new RectangleF(0, 0, Width - 1, Height - 1), Padding.Top * 2))
            using (var fill = new SolidBrush(BackColor))
                e.Graphics.FillPath(fill, path);
        }
    }
}
