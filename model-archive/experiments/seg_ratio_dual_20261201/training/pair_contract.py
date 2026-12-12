"""仅本轮使用的数据合同：来源隔离、可靠掩码、无损背景置白。"""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageOps

TARGETS=('薯条','鸡翅','香肠')


def manifest_session(row):
    """旧CSV接口要求一组一个标签；原source_session仍留在JSON做跨类隔离。"""
    return row.get('source_group') or f"{row['label']}|{row.get('source_session') or 'unknown'}"


def make_masked_row(original,pair):
    return dict(original,kind='food_masked',actual_input=pair['masked224'],input_sha256=pair['masked224_sha256'],
        prepared_sha256=pair['masked224_sha256'],prepared_pixel_sha256=pair['masked224_pixel_sha256'],
        parent_source_sha256=pair['family_id'],mask_path=pair['mask_copy'],mask_sha256=pair['mask_copy_sha256'])


def assert_training_views(rows,pairs,canonical_rows):
    """比例名字之外，还要确认真正读入的是该来源的分割图，而非同源整图。"""
    kept=[r for r in canonical_rows if r['label'] not in TARGETS or r['kind']=='original']
    originals={r['family_id']:r for r in kept if r['kind']=='original'}
    if len(rows)!=len(kept)+len(pairs) or rows[:len(kept)]!=kept:raise ValueError('canonical original/other-class rows changed')
    for row,pair in zip(rows[len(kept):],pairs):
        if pair['family_id'] not in originals or row!=make_masked_row(originals[pair['family_id']],pair):
            raise ValueError('masked training row does not match its paired pixels')


def assert_csv_alignment(records,training,validation):
    expected=training+validation
    if len(records)!=len(expected):raise ValueError('CSV length differs')
    for record,row in zip(records,expected):
        values=(record['image_path'],record['food_label'],record['environment'],record['session_id'],record['split'])
        wanted=(row['actual_input'],row['label'],row['environment'],manifest_session(row),row['split'])
        if values!=wanted:raise ValueError('CSV redirects an input or changes its label/split')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_isolated(training,evaluation):
    """指纹、已知会话和路径均继承父来源；不能用改名逃过检查。"""
    fields=('family_id','raw_sha256','pixel_sha256','input_sha256','prepared_sha256','prepared_pixel_sha256')
    fingerprints={str(r[k]) for r in evaluation for k in fields if r.get(k)}
    sessions={str(r[k]) for r in evaluation for k in ('source_session','source_group','sampling_group')
              if r.get(k) and r[k] not in ('unknown','none')}
    paths={str(Path(r[k]).resolve()).casefold() for r in evaluation for k in ('source','actual_input') if r.get(k)}
    for row in training:
        if row.get('split')!='train':raise ValueError('non-training row')
        if any(str(row[k]) in fingerprints for k in fields if row.get(k)):raise ValueError('evaluation fingerprint')
        if any(str(row[k]) in sessions for k in ('source_session','source_group','sampling_group') if row.get(k)):raise ValueError('evaluation session')
        if any(str(Path(row[k]).resolve()).casefold() in paths for k in ('source','actual_input') if row.get(k)):raise ValueError('evaluation path')


def verify_candidate(annotation,original,evaluation):
    if (annotation.get('label') not in TARGETS or annotation.get('label')!=original.get('label')
        or annotation.get('split')!='train' or annotation.get('mask_status')!='verified'
        or annotation.get('mask_usage')!='full_food_only' or annotation.get('training_eligible') is not True):
        raise ValueError('mask not eligible for complete food view')
    assert_isolated([original],evaluation)
    if annotation['source_sha256']!=original['family_id']:raise ValueError('wrong parent family')
    if sha(original['source'])!=original['raw_sha256']:raise ValueError('original source changed')
    if sha(annotation['source_path'])!=annotation['source_copy_sha256']:raise ValueError('source copy changed')
    if annotation['source_copy_sha256']!=original['raw_sha256']:raise ValueError('source copy differs from parent')
    if sha(annotation['mask_path'])!=annotation['current_mask_sha256']:raise ValueError('mask changed')
    evidence=annotation.get('mask_evidence',[])
    if not evidence:raise ValueError('no visual evidence')
    for record in evidence:
        if record.get('current') is not True or sha(record['path'])!=record['sha256']:raise ValueError('visual evidence changed')


def apply_food_mask(image,mask):
    """保留原画布和每个食材像素；只将掩码以外的像素改为255。"""
    image=ImageOps.exif_transpose(image).convert('RGB');mask=mask.convert('L')
    if image.size!=mask.size:raise ValueError('mask size/orientation differs from image')
    pixels=np.asarray(image);values=np.asarray(mask)
    if not set(np.unique(values).tolist()).issubset({0,255}):raise ValueError('mask must be binary')
    foreground=values>0
    if not foreground.any() or foreground.all():raise ValueError('empty/full-image mask is not accepted')
    result=np.full_like(pixels,255);result[foreground]=pixels[foreground]
    return Image.fromarray(result)
