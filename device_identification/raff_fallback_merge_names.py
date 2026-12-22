import datetime
import os
import pickle
import collections
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


def scores_from_cms(cms):
    tp = np.diagonal(cms, axis1=1, axis2=2).astype(float)
    den = cms.sum(axis=1) + cms.sum(axis=2)
    F1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return F1, F1.mean(axis=1)


def get_group_predictions(predictions, similarities, indices, threshold):
    preds = np.where(np.asarray(similarities)[indices] < threshold,
                     4, np.asarray(predictions)[indices])
    return np.array([collections.Counter(row).most_common(1)[0][0] for row in preds])


if __name__ == '__main__':
    output_folder = r'../cross_result/fallback/'
    output_file_name = os.path.join(output_folder, 'device_recognition_result_fallback_' +
                                    str(datetime.datetime.now().timestamp()) + '.pkl')
    all_device_names = ['1A121FDF600B71', '2dbb8d16', '77b7048e', 'FA8361A00273', 'RFCW21JXNFF']
    global_names = all_device_names + ['unknown']
    fold_results = {}
    for unknown_name in all_device_names:
        input_file_name = os.path.join(output_folder, unknown_name + '.pkl')
        if not os.path.isfile(input_file_name):
            raise FileNotFoundError('Missing Leave-One-Out result: ' + input_file_name)
        with open(input_file_name, 'rb') as file:
            fold_results[unknown_name] = pickle.load(file)

    group_sizes = fold_results[all_device_names[0]]['segment number list']
    similarity_thresholds = np.asarray(fold_results[all_device_names[0]]['similarity thresholds'])
    for unknown_name in all_device_names:
        fold = fold_results[unknown_name]
        if list(fold['segment number list']) != list(group_sizes):
            raise ValueError('Inconsistent group sizes for ' + unknown_name)
        if not np.array_equal(fold['similarity thresholds'], similarity_thresholds):
            raise ValueError('Inconsistent threshold candidates for ' + unknown_name)
        if fold['device list'] != [name for name in all_device_names if name != unknown_name] + ['unknown']:
            raise ValueError('Inconsistent device labels for ' + unknown_name)
        for M in group_sizes:
            if len(fold['threshold confusion counts'][M]) != len(similarity_thresholds):
                raise ValueError('Inconsistent confusion matrix counts for ' + unknown_name)
    print('Loaded all five Leave-One-Out results.')

    # Choose ONE global threshold shared by all folds and all M.
    fold_macros = np.array([[scores_from_cms(fold_results[name]['threshold confusion counts'][M])[1]
                             for M in group_sizes] for name in all_device_names])
    best = int(np.argmax(fold_macros.mean(axis=(0, 1))))
    global_threshold = float(similarity_thresholds[best])
    global_thresholds = {M: global_threshold for M in group_sizes}
    global_macro_F1, local_macro_F1 = {}, {}
    for i, M in enumerate(group_sizes):
        global_macro_F1[M] = float(fold_macros[:, i, best].mean())
        local_macro_F1[M] = float(np.mean([fold_results[name]['macro F1'][M]
                                           for name in all_device_names]))
    print(f'Global threshold (shared by all folds and M): {global_threshold:.2f}')
    for name in all_device_names:
        print(f'Leave out {name}: Local threshold (shared by all M): '
              f"{fold_results[name]['best similarity threshold'][group_sizes[0]]:.2f}")

    # Keep ten result tables: Global and Local for each leave-one-out setting.
    fold_result_tables = {}
    for unknown_name in all_device_names:
        local_table = dict(fold_results[unknown_name])
        true_names = local_table['device list'][:-1] + [unknown_name]
        pred_names = local_table['device list']  # Label 4 means 'unknown' only for predictions.
        local_table['y device table'] = {
            M: [[true_names[int(a)], pred_names[int(b)]]
                for a, b in local_table['y device table'][M]]
            for M in group_sizes
        }
        global_table = dict(local_table)
        global_table['F1'] = []
        global_table['confusion matrix'] = []
        global_table['y device table'] = collections.defaultdict(list)
        global_table['macro F1'] = {}
        global_table['best similarity threshold'] = {}
        for M in group_sizes:
            threshold = global_thresholds[M]
            global_table['best similarity threshold'][M] = threshold
            indices, labels = local_table['group samples'][M]
            ys = get_group_predictions(local_table['raw predictions'],
                                       local_table['raw similarities'], indices, threshold)
            cm = confusion_matrix(labels, ys, labels=list(range(5)), normalize='true')
            global_table['confusion matrix'].append(cm)
            global_table['y device table'][M] = [[true_names[int(a)], pred_names[int(b)]] for a, b in zip(labels, ys)]
            counts = confusion_matrix(labels, ys, labels=list(range(5)))
            F1, macro = scores_from_cms(counts[np.newaxis, :, :])
            global_table['F1'].append(F1[0].tolist())
            global_table['macro F1'][M] = float(macro[0])
        fold_result_tables[unknown_name] = {'global': global_table, 'local': local_table}

    # One CSV: five independent folds, each showing Global / Local macro F1.
    csv_rows = []
    for M in group_sizes:
        row = {'M': M}
        for i, unknown_name in enumerate(all_device_names):
            tables = fold_result_tables[unknown_name]
            row[f'Leave {chr(65 + i)} (Global / Local)'] = (
                f"{tables['global']['macro F1'][M]:.3f} / "
                f"{tables['local']['macro F1'][M]:.3f}")
        row['Mean (Global / Local)'] = (f"{global_macro_F1[M]:.3f} / "
                                          f"{local_macro_F1[M]:.3f}")
        csv_rows.append(row)

    result_table = {'device list': global_names, 'segment number list': group_sizes,
                    'fold results': fold_result_tables, 'global similarity threshold': global_thresholds,
                    'global mean macro F1': global_macro_F1,
                    'local mean macro F1': local_macro_F1}
    os.makedirs(os.path.dirname(output_file_name), exist_ok=True)
    with open(output_file_name, 'wb') as file:
        pickle.dump(result_table, file)
    csv_file_name = output_file_name.replace('.pkl', '.csv')
    pd.DataFrame(csv_rows).to_csv(csv_file_name, index=False)
    print(pd.DataFrame(csv_rows).to_string(index=False))
    print('output ' + output_file_name)
    print('output ' + csv_file_name)
    print('Done')
