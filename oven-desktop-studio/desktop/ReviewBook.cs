using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class ReviewBook
{
    internal sealed class Sample
    {
        internal string Name, Label, Path, Before, After, Error;
        internal double ScoreBefore, ScoreAfter;
        internal bool Sidecar, Marked;
        internal string Outcome {
            get {
                if (Error != null) return Error == "照片内容重复" ? "重复照片" : "数据或识别问题";
                if (Before == null || After == null) return "未评估";
                if (Before == Label) return After == Label ? "两版正确" : "新版退步";
                return After == Label ? "新版认对" : "两版都错";
            }
        }
    }

    private static bool Photo(string name)
    {
        return new[] { ".jpg", ".jpeg", ".png", ".bmp", ".webp" }.Contains(System.IO.Path.GetExtension(name).ToLowerInvariant());
    }

    internal static List<Sample> Read(string[] sources, string temp, string[] labels, CancellationToken token)
    {
        var rows = new List<Sample>();
        var hashes = new Dictionary<string, Sample>();
        foreach (string source in sources) {
            if (Directory.Exists(source)) {
                foreach (string path in Directory.EnumerateFiles(source, "*", SearchOption.AllDirectories).Where(Photo)) {
                    token.ThrowIfCancellationRequested();
                    string name = path.Substring(source.TrimEnd('\\','/').Length).TrimStart('\\','/');
                    using (var input = File.OpenRead(path))
                        Add(rows, hashes, labels, name, path, new DirectoryInfo(source).Name, File.Exists(Path.ChangeExtension(path,".json")), input);
                }
                continue;
            }
            using (var zip = ZipFile.OpenRead(source)) {
                var names = new HashSet<string>(zip.Entries.Select(e => e.FullName.Replace('\\','/')), StringComparer.OrdinalIgnoreCase);
                foreach (var entry in zip.Entries.Where(e => Photo(e.FullName))) {
                    token.ThrowIfCancellationRequested();
                    string name = entry.FullName.Replace('\\','/');
                    string copy = Path.Combine(temp, Guid.NewGuid().ToString("N") + Path.GetExtension(name));
                    if (entry.Length > 30 * 1024 * 1024) {
                        rows.Add(new Sample { Name = name, Error = "单张照片超过 30 MB" }); continue;
                    }
                    using (var input = entry.Open())
                    using (var output = File.Create(copy)) input.CopyTo(output);
                    using (var input = File.OpenRead(copy))
                        Add(rows, hashes, labels, name, copy, Path.GetFileNameWithoutExtension(source), names.Contains(Path.ChangeExtension(name,".json").Replace('\\','/')), input);
                }
            }
        }
        return rows;
    }

    private static void Add(List<Sample> rows, Dictionary<string,Sample> hashes, string[] labels,
        string name, string path, string root, bool sidecar, Stream input)
    {
        string label = name.Split('\\','/').Reverse().Skip(1).FirstOrDefault(labels.Contains);
        if (label == null && labels.Contains(root)) label = root;
        var row = new Sample { Name = root + "/" + name, Label = label, Path = path, Sidecar = sidecar };
        rows.Add(row);
        string key;
        using (var sha = SHA256.Create()) key = Convert.ToBase64String(sha.ComputeHash(input));
        Sample previous;
        if (hashes.TryGetValue(key, out previous)) {
            if (previous.Label == row.Label) row.Error = "照片内容重复";
            else { row.Error = previous.Error = "同一照片有不同食材标签"; }
        } else hashes.Add(key,row);
        if (row.Label == null && row.Error == null) row.Error = "路径中未找到食材名";
    }

    internal static void Compare(List<Sample> rows, string before, string after, IProgress<int> progress, CancellationToken token)
    {
        using (var a = new Classifier(before))
        using (var b = new Classifier(after)) {
            a.Run(null); b.Run(null);
            int done = 0;
            foreach (var row in rows) {
                token.ThrowIfCancellationRequested();
                if (row.Error == null) {
                    try {
                        var x = a.Run(row.Path).candidates[0];
                        var y = b.Run(row.Path).candidates[0];
                        row.Before = x.name; row.ScoreBefore = x.score;
                        row.After = y.name; row.ScoreAfter = y.score;
                    } catch (Exception ex) { row.Error = ex.Message; }
                }
                if (progress != null) progress.Report(++done);
            }
        }
    }

    internal static void Export(string path, IEnumerable<Sample> rows, string before, string after, string scope)
    {
        using (var writer = new StreamWriter(path, false, new UTF8Encoding(true))) {
            writer.WriteLine("数据用途,照片,标签,旧版名称,旧版结果,旧版得分,新版名称,新版结果,新版得分,判定,待复查,同名标注,问题");
            foreach (var row in rows) {
                var fields = new[] { scope,row.Name,row.Label,before,row.Before,row.Before == null ? "" : row.ScoreBefore.ToString("P1"),
                    after,row.After,row.After == null ? "" : row.ScoreAfter.ToString("P1"), row.Outcome,row.Marked ? "是" : "",row.Sidecar ? "有" : "缺少",row.Error };
                writer.WriteLine(String.Join(",",fields.Select(Csv)));
            }
        }
    }

    private static string Csv(string value)
    {
        value = value ?? "";
        if (value.Length > 0 && "=+-@\t\r\n".IndexOf(value[0]) >= 0) value = "'" + value;
        return ((char)34) + value.Replace(((char)34).ToString(), new string((char)34, 2)) + ((char)34);
    }

    private sealed class Choice
    {
        internal string Name, Path;
        public override string ToString() { return Name; }
    }

    internal static async Task Show(Form owner)
    {
        await Task.Run(() => ModelLibrary.InstallBundled());
        var models = new List<Choice> { new Choice { Name = "内置基线" } };
        foreach (var folder in Directory.GetDirectories(ModelLibrary.Root)) {
            try {
                var data = new System.Web.Script.Serialization.JavaScriptSerializer().Deserialize<Dictionary<string,object>>(File.ReadAllText(Path.Combine(folder,"food.json")));
                object version, title;
                data.TryGetValue("version",out version); data.TryGetValue("name",out title);
                models.Add(new Choice { Path = folder, Name = (version ?? title ?? Path.GetFileName(folder)).ToString() });
            } catch (IOException) { } catch (ArgumentException) { } catch (InvalidOperationException) { }
        }
        string[] labels = ModelLibrary.FoodNames(null);
        string temp = Path.Combine(Path.GetTempPath(), "OvenReview-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try {
            using (var dialog = new Form { Text = "模型错题本", Width = 1130, Height = 740, MinimumSize = new Size(890,580), StartPosition = FormStartPosition.CenterParent }) {
                ShowDialog(owner,dialog,models,labels,temp);
            }
        } finally { Directory.Delete(temp,true); }
    }

    private static void ShowDialog(Form owner, Form dialog, List<Choice> models, string[] labels, string temp)
    {
        var page = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 4, Padding = new Padding(12) };
        page.RowStyles.Add(new RowStyle(SizeType.AutoSize)); page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        page.RowStyles.Add(new RowStyle(SizeType.Percent,100)); page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        var toolbar = new FlowLayoutPanel { Dock = DockStyle.Fill, AutoSize = true };
        var filters = new FlowLayoutPanel { Dock = DockStyle.Fill, AutoSize = true };
        var zip = new Button { Text = "添加 ZIP", AutoSize = true };
        var folder = new Button { Text = "添加文件夹", AutoSize = true };
        var clear = new Button { Text = "清空", AutoSize = true };
        var start = new Button { Text = "开始对比", AutoSize = true };
        var stop = new Button { Text = "停止", AutoSize = true, Enabled = false };
        var save = new Button { Text = "导出当前清单", AutoSize = true, Enabled = false };
        var mark = new Button { Text = "标记 / 取消复查", AutoSize = true, Enabled = false };
        var left = Pick(models.Cast<object>(),185); var right = Pick(models.Cast<object>(),185);
        int first = models.FindIndex(m => m.Name.StartsWith("A224_color", StringComparison.Ordinal));
        int second = models.FindIndex(m => m.Name.StartsWith("half_asparagus_color", StringComparison.Ordinal));
        left.SelectedIndex = first >= 0 && second >= 0 ? first : 0;
        right.SelectedIndex = second >= 0 ? second : Math.Min(1, models.Count - 1);
        var scope = Pick(new object[] { "素材排查", "独立测试集" },110);
        var filter = Pick(new object[] { "全部照片","新版退步","新版认对","两版都错","两版正确","待复查","数据问题" },120);
        var category = Pick(new object[]{"全部食材"}.Concat(labels.Cast<object>()),108);
        var status = new Label { Dock = DockStyle.Fill, AutoSize = true, Text = "添加有食材标签的文件夹或 ZIP，也可以直接拖入窗口。" };
        var split = new SplitContainer { Dock = DockStyle.Fill, Width = 1060, SplitterDistance = 640 };
        var grid = new DataGridView { Dock = DockStyle.Fill, ReadOnly = true, AllowUserToAddRows = false, AllowUserToDeleteRows = false,
            SelectionMode = DataGridViewSelectionMode.FullRowSelect, MultiSelect = false, RowHeadersVisible = false, AutoSizeColumnsMode = DataGridViewAutoSizeColumnsMode.Fill };
        foreach (var col in new[]{"照片","标签","旧版","新版","判定"}) grid.Columns.Add(col,col);
        grid.Columns[0].FillWeight = 220;
        var detail = new Label { Dock = DockStyle.Bottom, Height = 108, Padding = new Padding(8) };
        var photo = new PictureBox { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.FromArgb(39,39,39) };
        split.Panel1.Controls.Add(grid); split.Panel2.Controls.Add(photo); split.Panel2.Controls.Add(detail);
        toolbar.Controls.AddRange(new Control[]{zip,folder,clear,new Label{Text="旧版",AutoSize=true},left,new Label{Text="新版",AutoSize=true},right,start,stop});
        filters.Controls.AddRange(new Control[]{new Label { Text = "用途", AutoSize = true },scope,new Label { Text = "筛选", AutoSize = true },filter,category,mark,save});
        page.Controls.Add(toolbar,0,0); page.Controls.Add(filters,0,1); page.Controls.Add(split,0,2); page.Controls.Add(status,0,3);
        dialog.Controls.Add(page);
        var sources = new List<string>();
        var rows = new List<Sample>();
        CancellationTokenSource cancel = null;
        string beforeName = "", afterName = "", resultScope = "";
        Action<Sample> display = row => {
            if (photo.Image != null) { photo.Image.Dispose(); photo.Image = null; }
            mark.Enabled = row != null && cancel == null;
            detail.Text = row == null ? "" : "正确标签  " + row.Label + "\r\n旧版  " + row.Before + " " + row.ScoreBefore.ToString("P1") +
                "\r\n新版  " + row.After + " " + row.ScoreAfter.ToString("P1") + "\r\n" +
                (row.Error ?? (row.Sidecar ? "" : "缺少同名 JSON。当前标签来自目录。"));
            if (row == null || row.Path == null) return;
            try { photo.Image = Desk.ReadImage(row.Path); } catch { detail.Text += "\r\n无法显示原图"; }
        };
        Func<Sample> selected = () => grid.CurrentRow == null ? null : grid.CurrentRow.Tag as Sample;
        grid.SelectionChanged += (s,e) => display(selected());
        Action refresh = () => {
            string mode = filter.Text;
            grid.Rows.Clear();
            foreach (var row in rows.OrderBy(r => r.Outcome == "新版退步" ? 0 : r.Outcome == "两版都错" ? 1 : 2)) {
                if (category.SelectedIndex > 0 && category.Text != row.Label) continue;
                if (mode == "待复查" ? !row.Marked : mode == "数据问题" ? row.Error == null && row.Sidecar : mode != "全部照片" && row.Outcome != mode) continue;
                int i = grid.Rows.Add(row.Name,row.Label,row.Before,row.After,(row.Marked ? "★ " : "") + row.Outcome);
                grid.Rows[i].Tag = row;
            }
            if (grid.Rows.Count > 0) grid.CurrentCell = grid.Rows[0].Cells[0];
            display(selected());
            save.Enabled = cancel == null && grid.Rows.Count > 0;
        };
        Action<IEnumerable<string>> add = paths => {
            if (cancel != null) return;
            foreach (var path in paths)
                if ((Directory.Exists(path) || (File.Exists(path) && Path.GetExtension(path).Equals(".zip",StringComparison.OrdinalIgnoreCase))) && !sources.Contains(path,StringComparer.OrdinalIgnoreCase)) sources.Add(path);
            status.Text = "已选 " + sources.Count + " 个来源。 " + String.Join("、",sources.Select(p => Path.GetFileName(p)));
        };
        dialog.AllowDrop = grid.AllowDrop = photo.AllowDrop = true;
        foreach (var control in new Control[] { dialog, grid, photo }) {
            control.DragEnter += (s,e) => { if (cancel == null && e.Data.GetDataPresent(DataFormats.FileDrop)) e.Effect = DragDropEffects.Copy; };
            control.DragDrop += (s,e) => { var paths = e.Data.GetData(DataFormats.FileDrop) as string[]; if (paths != null) add(paths); };
        }
        zip.Click += (s,e) => { using(var pick = new OpenFileDialog{Filter="数据 ZIP|*.zip",Multiselect=true}) if(pick.ShowDialog(dialog)==DialogResult.OK) add(pick.FileNames); };
        folder.Click += (s,e) => { using(var pick = new FolderBrowserDialog()) if(pick.ShowDialog(dialog)==DialogResult.OK) add(new[]{pick.SelectedPath}); };
        clear.Click += (s,e) => { sources.Clear(); rows.Clear(); refresh(); status.Text="已清空。请添加照片来源。"; };
        filter.SelectedIndexChanged += (s,e) => refresh(); category.SelectedIndexChanged += (s,e) => refresh();
        mark.Click += (s,e) => { var row=selected(); if(row!=null){row.Marked=!row.Marked;if(filter.Text=="待复查")refresh();else grid.CurrentRow.Cells[4].Value=(row.Marked?"★ ":"")+row.Outcome;} };
        save.Click += (s,e) => {
            using(var pick=new SaveFileDialog{Filter="CSV 清单|*.csv",FileName="模型错题本.csv"}) if(pick.ShowDialog(dialog)==DialogResult.OK) {
                try { Export(pick.FileName,grid.Rows.Cast<DataGridViewRow>().Select(r=>(Sample)r.Tag),beforeName,afterName,resultScope); }
                catch(IOException ex){MessageBox.Show(dialog,ex.Message);}
            }
        };
        start.Click += async (s,e) => {
            if (sources.Count==0 || left.SelectedIndex==right.SelectedIndex) { status.Text="请添加照片来源，并选择两个不同的模型。"; return; }
            var a=(Choice)left.SelectedItem; var b=(Choice)right.SelectedItem;
            beforeName=a.Name; afterName=b.Name; resultScope=scope.Text;
            cancel=new CancellationTokenSource();
            var token=cancel.Token;
            var runFolder=Path.Combine(temp,Guid.NewGuid().ToString("N")); Directory.CreateDirectory(runFolder);
            foreach(var control in new Control[]{start,zip,folder,clear,left,right,scope,save,mark,filter,category}) control.Enabled=false;
            stop.Enabled=true;
            rows.Clear(); grid.Rows.Clear(); status.Text="正在检查照片和标签…";
            try {
                rows=await Task.Run(()=>Read(sources.ToArray(),runFolder,labels,token));
                status.Text="正在加载两版模型…";
                var progress=new Progress<int>(n=>{if(cancel!=null)status.Text="正在对比 "+n+" / "+rows.Count;});
                await Task.Run(()=>Compare(rows,a.Path,b.Path,progress,token));
                int checkedCount=rows.Count(r=>r.After!=null&&r.Error==null);
                status.Text=resultScope+" · 共 "+rows.Count+" 张，成功 "+checkedCount+" 张 · 旧版认对 "+rows.Count(r=>r.Before!=null&&r.Before==r.Label)+"，新版认对 "+rows.Count(r=>r.After!=null&&r.After==r.Label)+" · 退步 "+rows.Count(r=>r.Outcome=="新版退步")+" 张 · 重复 "+rows.Count(r=>r.Outcome=="重复照片")+" 张 · 缺 JSON "+rows.Count(r=>!r.Sidecar)+" 张";
            } catch(OperationCanceledException) {status.Text="已停止。已完成的结果仍可查看。";}
            catch(Exception ex){status.Text="对比无法完成："+ex.Message;}
            finally {
                cancel.Dispose(); cancel=null; stop.Enabled=false;
                foreach(var control in new Control[]{start,zip,folder,clear,left,right,scope,filter,category})control.Enabled=true;
                refresh();
            }
        };
        stop.Click += (s,e) => { if(cancel!=null) cancel.Cancel(); };
        dialog.FormClosing += (s,e) => { if(cancel!=null){cancel.Cancel(); e.Cancel=true; status.Text="正在停止，完成后可以关闭。";} };
        Appearance.Attach(dialog);
        try { dialog.ShowDialog(owner); } finally { if(photo.Image!=null) photo.Image.Dispose(); }
    }

    private static ComboBox Pick(IEnumerable<object> items, int width)
    {
        var box = new ComboBox { Width = width, DropDownStyle = ComboBoxStyle.DropDownList };
        box.Items.AddRange(items.ToArray()); box.SelectedIndex = 0;
        return box;
    }
}


