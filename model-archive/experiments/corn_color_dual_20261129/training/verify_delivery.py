"""核对已完成评分与交付内容；只做一致性检查，不重新选择或训练模型。"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/玉米色调增强双模型_20261129'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_cohort(value, names):
    """从逐图预测重新计数，防止报告总分、逐类分数和混淆去向不一致。"""
    predictions = value['predictions']
    assert len(predictions) == value['total']
    assert sum(p['true_label'] == p['predicted_label'] for p in predictions) == value['correct']
    assert math.isclose(value['accuracy'], value['correct'] / value['total'])
    assert math.isfinite(value['loss'])
    matrix = [[0] * len(names) for _ in names]
    for p in predictions:
        matrix[names.index(p['true_label'])][names.index(p['predicted_label'])] += 1
        assert 0 <= p['confidence'] <= 1 and 0 <= p['true_label_probability'] <= 1
    assert matrix == value['confusion_matrix']
    assert set(value['per_class']) == set(names)
    for name in names:
        index = names.index(name)
        item = value['per_class'][name]
        total = sum(matrix[index])
        assert item['correct'] == matrix[index][index] and item['total'] == total
        assert item['accuracy'] == (item['correct'] / total if total else None)
        assert item['misclassified_as'] == {
            label: matrix[index][j] for j, label in enumerate(names)
            if j != index and matrix[index][j]
        }
    rated = [(name, value['per_class'][name]) for name in names if value['per_class'][name]['total']]
    worst = sorted(rated, key=lambda x: (x[1]['accuracy'], names.index(x[0])))[:3]
    assert value['worst_three'] == [dict(label=name, **v) for name, v in worst]


def main():
    import torch
    result = load(RUN / 'final_evaluation.json')
    assert result['status'] == 'completed' and result['image_size'] == 224
    assert result['field_or_stress_used_for_selection'] is False
    runtime_contract = RUN / 'fp32_evaluation_runtime_contract.json'
    runtime = load(runtime_contract)
    assert sha(runtime_contract) == result['runtime_contract_sha256']
    assert sha(RUN / 'evaluate_fp32.py') == runtime['launcher_sha256']
    assert sha(RUN / 'evaluate_locked.py') == runtime['evaluator_sha256']
    assert result['runtime_settings'] == runtime['settings']
    assert result['recovery_changed_weights_or_selection'] is False
    completion = load(RUN / 'fp32_evaluation_completed.json')
    assert sha(RUN / 'final_evaluation.json') == completion['final_evaluation_sha256']
    assert completion['all_four_models_same_precision']
    for path, digest in load(RUN / 'first_scoring_tf32/audit.json')['files_sha256'].items():
        assert sha(RUN / 'first_scoring_tf32' / path) == digest
    contract = RUN / 'evaluation_contract.json'
    assert sha(contract) == load(RUN / 'EVALUATION_STARTED.json')['evaluation_contract_sha256']
    for path, expected in load(contract)['files_sha256'].items():
        assert sha(path) == expected, path
    names = load(RUN / 'class_names.json')
    index = load(OUT / '交付索引.json')
    assert load(OUT / '完整评测结果.json') == result
    checked = 0
    for model in result['results'].values():
        assert model['runtime_settings'] == runtime['settings']
        for cohort, value in model['cohorts'].items():
            check_cohort(value, names)
            expected = {'validation_original': 193, 'test_original': 167,
                        'validation_color': 12, 'test_color': 12, 'field_three': 3}[cohort]
            assert value['total'] == expected
            checked += 1

    # 任何源图、父模型、训练代码或压力图改动都会失败；不会自动更新旧指纹。
    frozen_count = 0
    for manifest in ['frozen_files.json', 'stress_frozen_files.json']:
        for path, expected in load(RUN / manifest).items():
            assert sha(path) == expected, path
            frozen_count += 1
    hashes = load(RUN / 'preflight.json')['code_and_configs_sha256']
    for path, expected in hashes.items():
        assert sha(path) == expected, path

    standalone = {}
    field = load(RUN / 'field_images.json')[1]
    for model in index['models']:
        arm = model['arm']
        folder = Path(model['path']).parent
        selected = result['locked_checkpoints'][arm]
        assert sha(model['path']) == selected['sha256'] == model['sha256']
        cp = torch.load(model['path'], map_location='cpu', weights_only=True)
        assert cp['image_size'] == 224 and cp['class_names'] == names
        assert cp['parent_checkpoint_sha256'] == selected['parent_sha256']
        assert cp['epoch'] == selected['epoch']
        assert cp['color_training']['color_views_seen_before_selection'] == 48
        history = load(RUN / arm / 'training/history.json')
        execution = load(RUN / arm / 'execution.json')
        assert execution['status'] == 'completed' and len(history) == execution['epochs'] >= 20
        assert all(math.isfinite(float(row[k])) for row in history
                   for k in ['train_loss', 'validation_loss', 'validation_accuracy'])
        actual_counts = load(RUN / arm / 'sample_counts.json')
        rows = load(RUN / arm / 'training.json')
        color_rows = [r for r in rows if r['kind'] == 'corn_color']
        assert len(rows) == 7744 and len(color_rows) == 48
        assert len({r['family_id'] for r in rows}) == 5590
        assert all(actual_counts[r['actual_input']] > 0 for r in color_rows)
        assert sum(actual_counts.values()) == execution['sample_reads']
        for path, digest in load(folder / '文件指纹.json').items():
            assert sha(folder / path) == digest, path
        # ZIP逐个成员与目录比对，除了CRC还要保证打包内容和实际交付目录完全一致。
        with zipfile.ZipFile(model['zip']) as archive:
            assert archive.testzip() is None
            expected_names = {p.relative_to(folder).as_posix() for p in folder.rglob('*')
                              if p.is_file() and '__pycache__' not in p.parts}
            assert set(archive.namelist()) == expected_names
            for name in archive.namelist():
                assert hashlib.sha256(archive.read(name)).hexdigest() == sha(folder / name)
        # 用包内代码在新CPU进程运行一次；不借用项目源码或训练进程中的已加载模型。
        env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
        env.pop('PYTHONPATH', None)
        completed = subprocess.run(
            [sys.executable, '-X', 'utf8', 'predict.py', field['source'],
             '--checkpoint', 'model.pt', '--device', 'cpu'],
            cwd=folder, env=env, capture_output=True, text=True, encoding='utf-8', check=True)
        observed = json.loads(completed.stdout.strip())
        scored = result['results']['new_' + arm]['cohorts']['field_three']['predictions'][1]
        assert observed['label'] == scored['predicted_label']
        assert math.isclose(observed['confidence'], scored['confidence'], abs_tol=1e-4)
        assert observed['image_size'] == 224 and observed['device'] == 'cpu'
        standalone[arm] = dict(label=observed['label'], confidence=observed['confidence'],
                               gpu_reference=scored['confidence'], fresh_cpu_process=True,
                               zip_sha256=sha(model['zip']))

    with (OUT / '每类原始验证与测试准确率.csv').open(encoding='utf-8-sig', newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [r['食材'] for r in csv_rows] == names
    record = dict(status='passed', checked_scoring_cohorts=checked,
                  unchanged_frozen_files=frozen_count, training_configs_and_code_unchanged=True,
                  all_model_package_hashes_verified=True, all_original_images_unchanged=True,
                  standalone_cpu=standalone, original_validation=193, original_test=167,
                  stress_sets_kept_separate=True, input_size=224,
                  board_conversion_tested=False, github_uploaded=False)
    (OUT / '最终核验.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    index.update(status='verified', final_verification=str(OUT / '最终核验.json'))
    (OUT / '交付索引.json').write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
