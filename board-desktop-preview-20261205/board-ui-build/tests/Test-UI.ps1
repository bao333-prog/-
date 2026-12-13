$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms
$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$assembly=[Reflection.Assembly]::LoadFrom((Join-Path $root 'OvenDesk-Board-Camera.exe'))
$type=$assembly.GetType('BoardDesk',$true)
$flags=[Reflection.BindingFlags]'Instance,NonPublic'
$form=$type.GetConstructor($flags,$null,[type[]]@([bool]),$null).Invoke(@($true))
function Field($name) { $type.GetField($name,$flags).GetValue($form) }
try {
    $form.ShowInTaskbar=$false
    $form.Opacity=0
    $form.Show()
    [Windows.Forms.Application]::DoEvents()
    $sample=Join-Path $root 'board-ui-build\samples\toast.png'
    $type.GetMethod('LoadPicture',$flags).Invoke($form,[object[]]@($sample.ToString())) | Out-Null
    $ingredient=Field 'ingredient'; $weight=Field 'weight'; $confirm=Field 'confirm'; $custom=Field 'custom'
    if($confirm.Enabled) { throw 'Confirmation enabled without ingredient' }
    $ingredient.SelectedItem='吐司'
    if(!$confirm.Enabled) { throw 'Confirmation disabled for valid ingredient' }
    $weight.Text='-1'
    if($confirm.Enabled) { throw 'Invalid weight accepted' }
    $weight.Text='120'
    if(!$confirm.Enabled) { throw 'Valid weight rejected' }
    $confirm.PerformClick()
    if((Field 'draft').Text -notmatch '120') { throw 'Confirmed summary is missing weight' }
    $weight.Text='121'
    if((Field 'draft').Text -match '已确认') { throw 'Stale summary survived edits' }
    $ingredient.SelectedIndex=$ingredient.Items.Count-1
    [Windows.Forms.Application]::DoEvents()
    if(!$custom.Visible -or $custom.Height -lt 20 -or $confirm.Enabled) { throw 'Custom ingredient layout invalid' }
    $custom.Text='测试食材'
    if(!$confirm.Enabled) { throw 'Custom ingredient rejected' }
    $type.GetMethod('SetImage',$flags).Invoke($form,@($null,'Cleared',$false)) | Out-Null
    if($confirm.Enabled -or (Field 'save').Enabled -or (Field 'identify').Enabled) { throw 'Clear did not reset actions' }
    'UI_STATE_TESTS_PASSED: confirmation weight_validation custom_ingredient stale_summary_clear remove_image'
} finally { $form.Close(); $form.Dispose() }
