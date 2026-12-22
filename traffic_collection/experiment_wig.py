import copy
from pathlib import Path
import random
import re
import subprocess
import time
import xml.etree.ElementTree as ET

import replay_wig
import wig


def prepare_recording(data):
    data = copy.deepcopy(data)
    if 'app_name' in data and 'graph_file' in data and 'wig' not in data:
        trace = copy.deepcopy(data)
        if isinstance(trace['operations'], dict):
            trace['operations'] = [trace['operations'][key]
                                   for key in sorted(trace['operations'], key=int)]
        data['wig'] = {'trace': trace}
    data.setdefault('page', {})
    if isinstance(data.get('operations'), list):
        data['operations'] = {str(index): operation
                              for index, operation in enumerate(data['operations'])}
    return data


def prepare(settings, data_root):
    root = Path(settings['__file__']).resolve().parent
    settings['_wig_root'] = root
    settings['_wig_data_root'] = root / data_root
    (root / 'recorded_path').mkdir(exist_ok=True)
    (root / 'wig').mkdir(exist_ok=True)
    (root / 'input').mkdir(exist_ok=True)
    apps = {settings['app_name']} if settings.get('app_name') else set()
    for source in sorted((root / 'recorded_path').glob('*.json')):
        data = wig.read_json(source)
        trace = data.get('wig', {}).get('trace', data)
        app_name = trace.get('app_name') or re.sub(r'_\d+(?:_user\d+)?$', '', source.stem)
        apps.add(app_name)
        if not settings.get('app_name'):
            settings['app_name'] = app_name
    if not apps:
        raise ValueError('请设置 app_name，或在 recorded_path 中放入录制 JSON。')
    for app_name in apps:
        path = root / 'input' / (app_name + '.txt')
        if not path.exists():
            path.write_text('', encoding='utf-8')
        for split in ('train_data', 'test_data'):
            for kind in ('pcap_data', 'txt_data'):
                (settings['_wig_data_root'] / split / kind
                 / settings['device_name'] / app_name).mkdir(parents=True, exist_ok=True)


def load_recording(settings, json_filename):
    data = settings.get('data')
    if data is None:
        data = wig.read_json(settings['_wig_root'] / 'recorded_path' / (json_filename + '.json'))
    if 'wig' in data:
        trace = copy.deepcopy(data['wig']['trace'])
    elif 'app_name' in data and 'graph_file' in data:
        trace = copy.deepcopy(data)
    else:
        operations = data['operations']
        if isinstance(operations, dict):
            operations = [operations[key] for key in sorted(operations, key=int)]
        trace = {'app_name': re.sub(r'_\d+(?:_user\d+)?$', '', json_filename),
                 'source_file': str(Path(settings.get('json_file', json_filename + '.json')).resolve()),
                 'label': json_filename, 'operations': copy.deepcopy(operations)}
    graph_file = Path(trace.get('graph_file', ''))
    if not graph_file.is_file():
        graph_file = settings['_wig_root'] / 'wig' / (trace['app_name'] + '.json')
    if not graph_file.is_file():
        raise FileNotFoundError('缺少该 App 的 WIG，请先用录制器建图：' + str(graph_file))
    graph = wig.read_json(graph_file)
    if graph['app_name'] != trace['app_name']:
        raise ValueError('录制 JSON 与 WIG 的 App 包名不同。')
    trace['graph_file'] = str(graph_file.resolve())
    graph_widgets = [{'key': key} for key in graph['nodes'].values()]
    for index, operation in enumerate(trace['operations']):
        operation.setdefault('source_index', index)
        if not operation.get('wig_key'):
            found = wig.recorded_widget(operation, graph_widgets)
            if found:
                operation['wig_key'] = found['key']
            else:
                raise ValueError('动作 #%s 缺少 WIG 控件，请补充该动作的录制证据。'
                                 % operation['source_index'])
    if not trace['operations']:
        raise ValueError('录制数据中没有操作记录。')
    return trace, graph


def input_words(settings, app_name, trace):
    path = settings['_wig_root'] / 'input' / (app_name + '.txt')
    if not path.exists():
        words = list(dict.fromkeys(operation['input_text'] for operation in trace['operations']
                                   if operation.get('input_text')))
        path.write_text('\n'.join(words), encoding='utf-8')
    try:
        words = path.read_text(encoding='utf-8-sig').splitlines()
    except UnicodeDecodeError:
        words = path.read_text(encoding='gb18030').splitlines()
    settings['input_path'] = str(path)
    settings['input_lines'] = [word.strip() for word in words if word.strip()]
    return settings['input_lines']


def round_trace(settings, trace, mutation_enabled, words):
    result = copy.deepcopy(trace)
    previous_recorded = trace['operations'][0]['timestamp']
    replay_timestamp = previous_recorded
    for index, operation in enumerate(result['operations']):
        source_index = operation['source_index']
        status = settings['mutation_enabled'].setdefault(
            source_index, {'enabled': True, 'operation_type': operation['operation_type']})
        failures = settings['mutation_error_counts'].get(source_index, 0)
        if failures >= 2:
            status['enabled'] = False
        enabled = bool(mutation_enabled and status['enabled']
                       and operation.get('mutation', 1) not in (0, '0', False))
        operation['wig_mutation_enabled'] = enabled
        recorded_timestamp = operation['timestamp']
        if index:
            interval = recorded_timestamp - previous_recorded
            replay_timestamp += interval * (random.uniform(0.7, 1.3) if enabled else 1)
        operation['timestamp'] = replay_timestamp
        previous_recorded = recorded_timestamp
        if enabled and operation['operation_type'] == 'input':
            if settings.get('is_input_list', 1):
                if words:
                    operation['input_text'] = random.choice(words)
            else:
                text = operation.get('input_text', '')
                candidate = settings['spark_api'].ask_ai(
                    'Provide a single word in the same category as “%s”. Reply with the word only.' % text)
                if candidate.strip():
                    operation['input_text'] = candidate.strip()
    for index, operation in enumerate(result['operations']):
        operation['interval'] = (result['operations'][index+1]['timestamp'] - operation['timestamp']
                                 if index+1 < len(result['operations']) else 0)
    return result


def xpath(operation):
    if operation.get('executed_xpath'):
        return operation['executed_xpath']
    if operation.get('widget_key'):
        return operation['widget_key'][4]
    return '/' + '/'.join("*[@class='%s' and @index='%s']" % (part[1], part[2])
                          for part in reversed(operation['wig_key']))


class ExperimentDevice(replay_wig.AdbDevice):
    def __init__(self, settings, json_filename):
        super().__init__(settings['device_name'])
        self.settings = settings
        self.ui = settings['d']
        self.json_filename = json_filename
        self.in_activity = False
        self.last_action = None

    def widgets(self, app_name):
        return wig.widgets_from_xml(self.ui.dump_hierarchy(), app_name)

    def start_capture(self, name):
        super().start_capture(name)
        self.in_activity = True

    def stop_capture(self, target):
        self.in_activity = False
        return super().stop_capture(target)

    def prepare_operation(self, operation, found):
        self.last_action = operation['source_index']
        operation['executed_xpath'] = xpath(operation)
        if not operation.get('wig_mutation_enabled'):
            return found
        if operation['operation_type'] == 'click':
            controls = self.settings['similar_controls']
            xml = self.ui.dump_hierarchy()
            elements = controls.flatten_ui_tree(controls.build_element_tree(ET.fromstring(xml)))
            candidate = next((element for element in elements
                              if controls.get_bounds(element) == found['bounds']), None)
            group = controls.find_similar_in_groups(candidate, controls.group_similar_elements(elements))
            alternatives = [element for element in (group or []) if element is not candidate]
            if alternatives:
                selected = random.choice(alternatives)
                bounds = controls.get_bounds(selected)
                matching = next((widget for widget in wig.widgets_from_xml(xml, operation['wig_key'][0][0])
                                 if widget['bounds'] == bounds
                                 and widget['key'][0][1] == selected.info['className']), None)
                if matching:
                    operation['executed_xpath'] = controls.generate_xpath_lite(selected)
                    operation['executed_wig_key'] = matching['key']
                    return matching
        elif operation['operation_type'].startswith('swipe_'):
            operation['swipe_repeats'] = random.randint(1, 3)
        return found

    def perform(self, operation, found):
        kind = operation['operation_type']
        stat = ('swipe' if kind.startswith('swipe_') else
                'search' if kind == 'submit' else kind)
        try:
            if kind == 'click':
                left, top, right, bottom = found['bounds']
                self.ui.click((left+right)/2, (top+bottom)/2)
            elif kind == 'input':
                left, top, right, bottom = found['bounds']
                self.ui.click((left+right)/2, (top+bottom)/2)
                self.ui.send_keys(operation.get('input_text', ''), clear=True)
                self.ui.set_fastinput_ime(False)
            else:
                for _ in range(operation.get('swipe_repeats', 1)):
                    super().perform(operation, found)
        except Exception:
            if self.in_activity:
                self.record_stat(stat, 0)
            raise
        if self.in_activity:
            self.record_stat(stat, 1)

    def record_stat(self, kind, success):
        with open(self.settings['_wig_root'] / (kind + '.txt'), 'a', encoding='utf-8') as f:
            f.write('%s, %s, %s' % (self.json_filename, self.serial, success))


def playback(settings, json_filename, epoch, mutation_enabled):
    trace, graph = load_recording(settings, json_filename)
    settings['app_name'] = trace['app_name']
    words = input_words(settings, trace['app_name'], trace)
    split = 'test_data' if 'user3' in json_filename else 'train_data'
    base = settings['_wig_data_root'] / split
    suffix = Path(settings['device_name']) / trace['app_name'] / json_filename
    pcap_folder = base / 'pcap_data' / suffix
    log_folder = base / 'txt_data' / suffix
    pcap_folder.mkdir(parents=True, exist_ok=True)
    log_folder.mkdir(parents=True, exist_ok=True)
    iteration = 0
    while iteration < epoch:
        print('回放 %d / %d，文件：%s' % (iteration+1, epoch, json_filename), flush=True)
        device = ExperimentDevice(settings, json_filename)
        try:
            current_trace = round_trace(settings, trace, mutation_enabled, words)
            ts = max(int(time.time()*1000), settings.get('_wig_last_stamp', 0)+1)
            settings['_wig_last_stamp'] = ts
            name = json_filename + '_' + str(ts)
            result = replay_wig.replay(device, graph, current_trace, pcap_folder,
                                       tail_seconds=12, sample_name=name, log_folder=log_folder,
                                       prepare_operation=device.prepare_operation)
        except (ValueError, RuntimeError, subprocess.SubprocessError) as error:
            if device.last_action is not None:
                counts = settings['mutation_error_counts']
                counts[device.last_action] = counts.get(device.last_action, 0)+1
            with open(settings['_wig_root'] / 'error.log', 'a', encoding='utf-8') as f:
                f.write('回放轮次: %s, 文件: %s —— %s\n' % (iteration+1, json_filename, error))
            print('本轮失败，清理后重试：', error, flush=True)
            continue
        lines = []
        for event in result['events']:
            if event['phase'] != 'activity':
                continue
            operation = event['operation']
            line = ('operation_index:#%s: operation_type:%s, current_time:%.3f, Xpath:%s'
                    % (operation['source_index'], operation['operation_type'], event['time'], xpath(operation)))
            if operation['operation_type'] == 'input':
                line += ', input_text:' + operation.get('input_text', '')
            line += ', scheduled_at:%.6f, started_at:%.6f, delay_seconds:%.6f' % (
                event['scheduled_at'], event['started_at'], event['delay_seconds'])
            lines.append(line)
        (log_folder / (name + '.txt')).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        result.update(iteration=iteration+1, mutation_enabled=bool(mutation_enabled))
        wig.write_json(log_folder / (name + '.json'), result)
        iteration += 1
        print('本轮成功，PCAP：', result['pcap'], flush=True)
    print('回放完成！', flush=True)

