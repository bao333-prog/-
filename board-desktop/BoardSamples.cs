using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Web.Script.Serialization;

internal sealed class BoardSettings
{
    public string folder { get; set; }
    public string camera { get; set; }
    public int brightness { get; set; }
    public int contrast { get; set; }
    public decimal exposure { get; set; }

    internal static readonly string Home = Environment.GetEnvironmentVariable("OVENDESK_BOARD_STUDIO_HOME") ??
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OvenDeskBoardStudio");

    internal BoardSettings()
    {
        folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyPictures), "箱见板端样本");
        contrast = 100;
    }

    internal static BoardSettings Load()
    {
        try {
            var stored = new JavaScriptSerializer().Deserialize<BoardSettings>(File.ReadAllText(Path.Combine(Home, "settings.json")));
            return stored != null && !String.IsNullOrWhiteSpace(stored.folder) ? stored : new BoardSettings();
        }
        catch (IOException) { return new BoardSettings(); }
        catch (ArgumentException) { return new BoardSettings(); }
        catch (InvalidOperationException) { return new BoardSettings(); }
    }

    internal void Save()
    {
        Directory.CreateDirectory(Home);
        BoardSamples.WriteAtomic(Path.Combine(Home, "settings.json"), Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(this)));
    }

    internal Bitmap Adjust(Image source)
    {
        if (brightness == 0 && contrast == 100 && exposure == 0) return new Bitmap(source);
        float contrastScale = contrast / 100f;
        float scale = contrastScale * (float)Math.Pow(2.0, (double)exposure / 2.2);
        float shift = brightness / 100f + (1 - contrastScale) / 2;
        var matrix = new ColorMatrix();
        matrix.Matrix00 = matrix.Matrix11 = matrix.Matrix22 = scale;
        matrix.Matrix40 = matrix.Matrix41 = matrix.Matrix42 = shift;
        var output = new Bitmap(source.Width, source.Height);
        using (var g = Graphics.FromImage(output))
        using (var attributes = new ImageAttributes()) {
            attributes.SetColorMatrix(matrix);
            g.DrawImage(source, new Rectangle(Point.Empty, output.Size), 0, 0, source.Width, source.Height, GraphicsUnit.Pixel, attributes);
        }
        return output;
    }

    internal bool Adjusted { get { return brightness != 0 || contrast != 100 || exposure != 0; } }
}

internal sealed class BoardSample
{
    internal readonly string Id = Guid.NewGuid().ToString("N");
    internal string Label, Batch, Extension, Source, Device, State;
    internal int Width, Height, DeviceIndex = -1;
    internal int? Weight;
    internal byte[] Photo, Pixels;
    private byte[] orientedPreview;
    internal BoardResult Result;
    internal double? TotalMilliseconds;
    internal readonly DateTimeOffset Captured = DateTimeOffset.Now;
    internal bool Adjusted, Saved;
    internal int Brightness, Contrast;
    internal decimal Exposure;

    internal static BoardSample Camera(byte[] raw, string batch, string device, int deviceIndex, BoardSettings settings)
    {
        byte[] photo = raw;
        using (var stream = new MemoryStream(raw))
        using (var image = Image.FromStream(stream)) {
            if (settings.Adjusted) {
                using (var corrected = settings.Adjust(image))
                using (var encoded = new MemoryStream())
                using (var parameters = new EncoderParameters(1)) {
                    parameters.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, 95L);
                    corrected.Save(encoded, ImageCodecInfo.GetImageEncoders().Single(c => c.FormatID == ImageFormat.Jpeg.Guid), parameters);
                    photo = encoded.ToArray();
                }
            }
        }
        var sample = new BoardSample {
            Photo = photo, Batch = batch, Extension = ".jpg", Source = "摄像头", Device = device, DeviceIndex = deviceIndex,
            Adjusted = settings.Adjusted, Brightness = settings.brightness, Contrast = settings.contrast, Exposure = settings.exposure
        };
        using (var input = new MemoryStream(photo))
        using (var image = Image.FromStream(input)) sample.SetPixels(image);
        return sample;
    }

    internal static BoardSample FilePhoto(string path, string batch)
    {
        using (var image = BoardImage.ReadImage(path)) {
            var photo = new BoardSample { Photo = File.ReadAllBytes(path), Batch = batch,
                Extension = Path.GetExtension(path).ToLowerInvariant(), Source = Path.GetFileName(path), Device = "", Contrast = 100 };
            photo.SetPixels(image);
            double scale = Math.Min(1.0, 960.0 / Math.Max(image.Width, image.Height));
            using (var screen = new Bitmap(image, Math.Max(1, (int)(image.Width * scale)), Math.Max(1, (int)(image.Height * scale))))
            using (var encoded = new MemoryStream()) {
                screen.Save(encoded, ImageFormat.Png);
                photo.orientedPreview = encoded.ToArray();
            }
            return photo;
        }
    }

    private void SetPixels(Image image)
    {
        Width = image.Width; Height = image.Height;
        using (var tile = AppRuntime.Tile(image)) Pixels = AppRuntime.Pixels(tile);
    }

    internal Bitmap Thumbnail()
    {
        using (var stream = new MemoryStream(orientedPreview ?? Photo))
        using (var image = Image.FromStream(stream)) return new Bitmap(image);
    }
}

internal static class BoardSamples
{
    internal static void WriteAtomic(string path, byte[] bytes)
    {
        string stage = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try {
            File.WriteAllBytes(stage, bytes);
            if (File.Exists(path)) File.Replace(stage, path, null);
            else File.Move(stage, path);
        } finally { if (File.Exists(stage)) File.Delete(stage); }
    }

    internal static void Save(string root, BoardSample sample)
    {
        if (!BoardClient.Labels.Contains(sample.Label)) throw new InvalidDataException("请选择 14 类中的正确食材。");
        string folder = Path.Combine(root, sample.Label);
        Directory.CreateDirectory(folder);
        string stem = sample.Captured.ToString("yyyyMMdd-HHmmss-fff") + "-" + sample.Id;
        string file = stem + sample.Extension;
        string imagePath = Path.Combine(folder, file);
        string jsonPath = Path.Combine(folder, stem + ".json");
        string digest;
        using (var sha = SHA256.Create()) digest = BitConverter.ToString(sha.ComputeHash(sample.Photo)).Replace("-", "").ToLowerInvariant();
        var metadata = new {
            schema = "het-oven-capture/2", image_file = file, sample_prefix = sample.Label,
            created_host_local = sample.Captured.ToString("o"), width = sample.Width, height = sample.Height,
            format = sample.Extension.TrimStart('.').ToUpperInvariant(),
            source_representation = sample.DeviceIndex < 0 ? "imported_image" : "full_decoded_camera_frame",
            sensor_raw = false, resized = false, cropped = false, sha256 = digest, label_status = "confirmed",
            label = sample.Label, weight_grams = sample.Weight, initial_state = sample.State,
            camera_context = new { camera_alias = sample.Device, session_id = sample.Batch, physical_sample_id = sample.Batch,
                device_index = sample.DeviceIndex, device_name = sample.Device, human_label_confirmed = true },
            image_adjustments = new { applied = sample.Adjusted, brightness = sample.Brightness, contrast = sample.Contrast, exposure_ev = sample.Exposure },
            board_result = sample.Result, end_to_end_ms = sample.TotalMilliseconds
        };
        var bytes = new UTF8Encoding(false).GetBytes(new JavaScriptSerializer().Serialize(metadata));
        WriteAtomic(imagePath, sample.Photo);
        try { WriteAtomic(jsonPath, bytes); }
        catch { File.Delete(imagePath); throw; }
    }

    internal static int Export(string root, string target)
    {
        string stage = target + "." + Guid.NewGuid().ToString("N") + ".tmp";
        int count = 0;
        var json = new JavaScriptSerializer();
        try {
            using (var zip = ZipFile.Open(stage, ZipArchiveMode.Create)) {
                foreach (var label in BoardClient.Labels) {
                    string folder = Path.Combine(root, label);
                    if (!Directory.Exists(folder)) continue;
                    foreach (string sidecar in Directory.EnumerateFiles(folder, "*.json")) {
                        var data = json.DeserializeObject(File.ReadAllText(sidecar)) as System.Collections.Generic.Dictionary<string, object>;
                        object name, state;
                        if (data == null || !data.TryGetValue("label_status", out state) || !Equals(state, "confirmed") ||
                            !data.TryGetValue("image_file", out name)) continue;
                        string file = name as string;
                        if (String.IsNullOrWhiteSpace(file) || Path.GetFileName(file) != file ||
                            !new[]{".jpg",".jpeg",".png",".webp"}.Contains(Path.GetExtension(file).ToLowerInvariant()) ||
                            !String.Equals(Path.GetFileNameWithoutExtension(file), Path.GetFileNameWithoutExtension(sidecar), StringComparison.OrdinalIgnoreCase)) continue;
                        string image = Path.Combine(folder, file);
                        if (!File.Exists(image)) continue;
                        zip.CreateEntryFromFile(image, label + "/" + file);
                        zip.CreateEntryFromFile(sidecar, label + "/" + Path.GetFileName(sidecar));
                        count++;
                    }
                }
            }
            if (count == 0) throw new IOException("这个目录还没有可导出的已确认样本。");
            if (File.Exists(target)) File.Replace(stage,target,null);
            else File.Move(stage,target);
            return count;
        } finally { if (File.Exists(stage)) File.Delete(stage); }
    }
}
