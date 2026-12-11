using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Windows.Forms;

internal static class StudioVisuals
{
    internal static readonly Color Paper = Color.FromArgb(245, 243, 238);
    internal static readonly Color Ink = Color.FromArgb(24, 25, 35);
    internal static readonly Color Muted = Color.FromArgb(84, 87, 106);
    internal static readonly Color Blue = Color.FromArgb(37, 69, 255);
    internal static readonly Color Tint = Color.FromArgb(233, 237, 255);
    internal static readonly Color Orange = Color.FromArgb(255, 99, 46);
    internal static readonly Color Night = Color.FromArgb(26, 29, 47);
    internal static readonly Color Line = Color.FromArgb(221, 221, 229);

    internal static GraphicsPath Rounded(RectangleF bounds, float radius)
    {
        float diameter = Math.Max(1, Math.Min(radius * 2, Math.Min(bounds.Width, bounds.Height)));
        var path = new GraphicsPath();
        path.AddArc(bounds.Left, bounds.Top, diameter, diameter, 180, 90);
        path.AddArc(bounds.Right - diameter, bounds.Top, diameter, diameter, 270, 90);
        path.AddArc(bounds.Right - diameter, bounds.Bottom - diameter, diameter, diameter, 0, 90);
        path.AddArc(bounds.Left, bounds.Bottom - diameter, diameter, diameter, 90, 90);
        path.CloseFigure();
        return path;
    }

    // Original oven illustration. Drawn at the current scale with no external assets.
    internal static void Oven(Graphics graphics, Rectangle bounds, bool connected, bool happy)
    {
        var state = graphics.Save();
        try {
            float scale = Math.Min(bounds.Width / 176f, bounds.Height / 112f);
            if (scale <= 0) return;
            graphics.TranslateTransform(bounds.X + (bounds.Width - 176 * scale) / 2,
                bounds.Y + (bounds.Height - 112 * scale) / 2);
            graphics.ScaleTransform(scale, scale);
            graphics.SmoothingMode = SmoothingMode.AntiAlias;
            using (var blue = new SolidBrush(Blue))
            using (var orange = new SolidBrush(Orange))
            using (var white = new SolidBrush(Color.White))
            using (var night = new SolidBrush(Night))
            using (var bluePen = new Pen(Blue, 4))
            using (var whitePen = new Pen(Color.White, 2.5f)) {
                graphics.FillEllipse(blue, 30, 2, 112, 106);
                graphics.FillPolygon(orange, new[] { new Point(136, 15), new Point(142, 29), new Point(157, 32),
                    new Point(142, 38), new Point(136, 52), new Point(131, 38), new Point(117, 32), new Point(131, 28) });
                graphics.FillRectangle(night, 44, 28, 87, 63);
                graphics.FillRectangle(white, 39, 22, 87, 62);
                graphics.FillRectangle(night, 47, 42, 71, 34);
                graphics.FillRectangle(orange, 47, 30, 31, 4);
                graphics.FillEllipse(blue, 101, 27, 7, 7);
                graphics.FillEllipse(blue, 111, 27, 7, 7);
                graphics.FillEllipse(white, 63, 52, 5, 7);
                graphics.FillEllipse(white, 94, 52, 5, 7);
                if (happy) graphics.DrawArc(whitePen, 73, 52, 17, 16, 17, 146);
                else graphics.DrawLine(whitePen, 78, 65, 85, 65);
                if (connected) {
                    graphics.FillRectangle(orange, 11, 66, 25, 19);
                    graphics.FillRectangle(orange, 16, 62, 10, 5);
                    graphics.FillEllipse(night, 18, 69, 12, 12);
                } else {
                    graphics.DrawBezier(bluePen, 44, 81, 28, 109, 15, 87, 19, 76);
                    graphics.FillRectangle(orange, 13, 66, 13, 12);
                    graphics.FillRectangle(orange, 15, 61, 3, 6);
                    graphics.FillRectangle(orange, 21, 61, 3, 6);
                }
            }
        } finally { graphics.Restore(state); }
    }

    internal static void EmptyPreview(PictureBox box, Graphics graphics, string hint, bool connected)
    {
        if (box.Image != null) return;
        var area = box.ClientRectangle;
        if (area.Height < 45) return;
        int size = Math.Min(148, area.Height - 45);
        int top = (area.Height - size - 28) / 2;
        Oven(graphics, new Rectangle(0, top, area.Width, size), connected, false);
        TextRenderer.DrawText(graphics, hint, box.Font, new Rectangle(0, top + size, area.Width, 28),
            Color.White, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter);
    }
}

internal sealed class CandidateChart : Control
{
    private Candidate[] candidates = new Candidate[0];

    internal CandidateChart()
    {
        SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
        BackColor = Color.White;
        AccessibleRole = AccessibleRole.Graphic;
        AccessibleName = "前三名识别概率";
    }

    internal void UpdateCandidates(Candidate[] values)
    {
        candidates = values ?? new Candidate[0];
        AccessibleDescription = String.Join("，", Array.ConvertAll(candidates, item => item.label + " " + item.probability.ToString("P1")));
        Invalidate();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        if (candidates.Length == 0) return;
        int rowHeight = Height / 3;
        int barHeight = Math.Max(4, rowHeight / 6);
        for (int i = 0; i < Math.Min(3, candidates.Length); i++) {
            var item = candidates[i];
            var textArea = new Rectangle(0, i * rowHeight, Width, rowHeight - barHeight - 5);
            TextRenderer.DrawText(e.Graphics, item.label, Font, textArea, StudioVisuals.Ink,
                TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            TextRenderer.DrawText(e.Graphics, item.probability.ToString("P1"), Font, textArea,
                i == 0 ? StudioVisuals.Blue : StudioVisuals.Muted,
                TextFormatFlags.Right | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding);
            var track = new Rectangle(0, textArea.Bottom, Width, barHeight);
            using (var trackBrush = new SolidBrush(StudioVisuals.Tint))
            using (var fill = new SolidBrush(i == 0 ? StudioVisuals.Blue : StudioVisuals.Orange)) {
                e.Graphics.FillRectangle(trackBrush, track);
                track.Width = (int)Math.Round(track.Width * Math.Max(0, Math.Min(1, item.probability)));
                if (track.Width > 0) e.Graphics.FillRectangle(fill, track);
            }
        }
    }
}
