
import argparse
import copy
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import tempfile
import time
import xml.etree.ElementTree as ET


def read_json(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         delete=False) as f:
            temporary = f.name
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def node_id(key):
    return hashlib.sha256(json.dumps(key, ensure_ascii=False).encode('utf-8')).hexdigest()


def widgets_from_xml(xml, app_name):
    widgets = []

    def visit(element, ancestors):
        attributes = element.attrib
        if element.tag != 'node':
            for child in element:
                visit(child, ancestors)
            return
        entry = [attributes.get('package', ''), attributes.get('class', ''),
                 attributes.get('index', '0')]
        bounds = list(map(int, re.findall(r'-?\d+', attributes.get('bounds', ''))))
        clickable = attributes.get('clickable') == 'true'
        scrollable = attributes.get('scrollable') == 'true'
        editable = ('EditText' in entry[1] or attributes.get('editable') == 'true')
        if (entry[0] == app_name and attributes.get('enabled', 'true') == 'true'
                and (clickable or scrollable or editable) and len(bounds) == 4
                and bounds[2] > bounds[0] and bounds[3] > bounds[1]):
            key = [entry + [attributes.get('resource-id', '')]] + list(reversed(ancestors))
            widgets.append({'key': key, 'bounds': bounds, 'clickable': clickable,
                            'scrollable': scrollable, 'editable': editable,
                            'focused': attributes.get('focused') == 'true',
                            'text': attributes.get('text', ''),
                            'description': attributes.get('content-desc', '')})
        for child in element:
            visit(child, ancestors + [entry])

    visit(ET.fromstring(xml), [])
    return widgets


def similarity(first, second):
    if not first or len(first) != len(second):
        return 0
    return sum(a == b for a, b in zip(first, second)) / len(first)


def find_widget(key, widgets, threshold=0.8):
    best = None
    best_score = -1
    for widget in widgets:
        candidate = widget['key']
        if key[0][0:2] != candidate[0][0:2]:
            continue
        if key[0][3] and candidate[0][3] and key[0][3] != candidate[0][3]:
            continue
        score = similarity(key, candidate)
        if score >= threshold and score > best_score:
            best, best_score = widget, score
    return best


def recorded_widget(operation, widgets):
    if operation.get('wig_key'):
        return find_widget(operation['wig_key'], widgets)
    if operation['operation_type'] in ('input', 'search', 'submit'):
        focused = [w for w in widgets if w.get('focused') and w.get('editable')]
        if len(focused) == 1:
            return focused[0]
    legacy = operation.get('widget_key')
    if legacy:
        candidates = [w for w in widgets if w['key'][0][0] == legacy[0]
                      and w['key'][0][1] == legacy[2]
                      and (not legacy[1] or w['key'][0][3] == legacy[1])]
        tokens = re.findall(r"@class='([^']+)' and @index='([^']+)'", legacy[4])
        for widget in candidates:
            suffix = [(part[1], part[2]) for part in reversed(widget['key'])]
            if tokens and suffix[-len(tokens):] == tokens:
                return widget
        if len(candidates) == 1:
            return candidates[0]
    return None


class Recording:
    """由原录制器调用，只保存本次录制的额外 UI 证据。"""
    def __init__(self):
        self.snapshots = []
        self.frames = []
        self.saved_operations = {}

    def observe(self, device, app_name, timestamp, page_index=None):
        started = time.monotonic()
        widgets = widgets_from_xml(device.dump_hierarchy(), app_name)
        timestamp += time.monotonic() - started
        self.snapshots.append({'time': timestamp, 'widgets': widgets})
        if page_index is not None:
            self.frames.append((timestamp, page_index, device.screenshot()))
            self.frames = [frame for frame in self.frames if timestamp - frame[0] <= 5]

    def save_actions(self, device, page_index, operations, image_folder,
                     annotation_folder=None, widgets=()):
        for index, operation in operations.items():
            version = (operation.get('timestamp'), operation.get('input_text'))
            if self.saved_operations.get(index) == version:
                continue
            folder = Path(image_folder)
            folder.mkdir(parents=True, exist_ok=True)
            images = [frame[2] for frame in self.frames if frame[1] == page_index]
            image = images[-1] if images else device.screenshot()
            path = folder / (str(index) + '.jpg')
            image.save(str(path))
            operation['screenshot'] = str(path.resolve())
            if annotation_folder:
                from PIL import ImageDraw
                annotated = image.copy()
                bounds = next((widget[1] for widget in widgets
                               if widget[0] == operation.get('widget_key')), None)
                if bounds:
                    left, right, top, bottom = bounds
                    ImageDraw.Draw(annotated).rectangle((left, top, right, bottom),
                                                        outline='red', width=2)
                target = Path(annotation_folder) / path.name
                target.parent.mkdir(parents=True, exist_ok=True)
                annotated.save(str(target))
                operation['annotated_screenshot'] = str(target.resolve())
            # 合并输入仍使用原动作编号，后续输入更新覆盖同名截图。
            self.saved_operations[index] = version
  

    def save(self, source, app_name, device, timestamp):
        self.observe(device, app_name, timestamp)
        graph, trace = save_recording(source, app_name, self.snapshots)
        print('新增 WIG 已保存：', trace['graph_file'], '边数：', len(graph['edges']))


def save_recording(source, app_name, snapshots, graph_folder=None):
    source = Path(source).resolve()
    data = read_json(source)
    graph_folder = Path(graph_folder or source.parent.parent / 'wig')
    graph_file = (graph_folder / (app_name + '.json')).resolve()
    operations = data['operations']
    items = (sorted(operations.items(), key=lambda item: int(item[0]))
             if isinstance(operations, dict) else list(enumerate(operations)))
    if not items or not snapshots:
        raise ValueError('构建 WIG 需要操作记录和 UI 快照。')
    snapshots = sorted(snapshots, key=lambda page: page['time'])
    enriched = []
    for index, original in items:
        operation = copy.deepcopy(original)
        operation['source_index'] = int(index)
        # ADB 事件到达和 UI 查询完成存在延迟，回查最近 5 秒内真实出现过的目标。
        before = [page for page in snapshots
                  if 0 <= operation['timestamp'] - page['time'] <= 5]
        widget = None
        for page in reversed(before):
            widget = recorded_widget(operation, page['widgets'])
            if widget:
                break
        if widget:
            operation['wig_key'] = widget['key']
        else:
            operation.pop('wig_key', None)
        enriched.append(operation)
    for index, operation in enumerate(enriched):
        operation['interval'] = (max(0, enriched[index+1]['timestamp'] - operation['timestamp'])
                                 if index + 1 < len(enriched) else 0)
    trace = {'app_name': app_name, 'source_file': str(source),
             'graph_file': str(graph_file), 'label': source.stem,
             'operations': enriched}
    # 同一 App 允许多份录制，重复导入同一文件会替换该文件的边，避免累积重复边。
    graph_folder.mkdir(parents=True, exist_ok=True)
    lock_file = Path(str(graph_file) + '.lock')
    deadline = time.monotonic() + 15
    while True:
        try:
            lock = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise RuntimeError('WIG 正被另一个录制任务写入：' + str(lock_file))
            time.sleep(0.1)
    try:
        graph = read_json(graph_file) if graph_file.exists() else {
            'version': 1, 'app_name': app_name, 'nodes': {}, 'edges': [], 'recordings': {}}
        graph['edges'] = [edge for edge in graph['edges'] if edge['source_file'] != str(source)]
        for page in snapshots:
            for widget in page['widgets']:
                graph['nodes'][node_id(widget['key'])] = widget['key']
        for index, operation in enumerate(enriched):
            if not operation.get('wig_key'):
                continue
            if index + 1 < len(enriched):
                next_time = enriched[index+1]['timestamp']
                following = [page for page in snapshots
                             if operation['timestamp'] < page['time'] <= next_time]
                after = following[-1]['widgets'] if following else []
            else:
                after = snapshots[-1]['widgets'] if snapshots[-1]['time'] > operation['timestamp'] else []
            for widget in after:
                graph['edges'].append({'from': node_id(operation['wig_key']),
                                       'to': node_id(widget['key']),
                                       'operation': operation, 'source_file': str(source)})
        graph['recordings'][str(source)] = {'trace': trace, 'snapshots': snapshots}
        write_json(graph_file, graph)
        data['wig'] = {'graph_file': str(graph_file), 'trace': trace}
        write_json(source, data)
    finally:
        os.close(lock)
        lock_file.unlink()
    return graph, trace


def split_trace(trace, start, end, label):
    if not 0 <= start <= end < len(trace['operations']):
        raise ValueError('活动起止操作序号超出范围，end 为包含在内的结束序号。')
    activity = copy.deepcopy(trace)
    activity['label'] = label
    activity['operations'] = activity['operations'][start:end+1]
    if any(not op.get('wig_key') for op in activity['operations']):
        raise ValueError('活动中有操作缺少控件，需补充 UI 证据或重新录制该动作。')
    activity['operations'][-1]['interval'] = 0
    activity['segment'] = {'start': start, 'end': end}
    return activity


def shortest_path(graph, current_widgets, target_key):
    if find_widget(target_key, current_widgets):
        return []
    adjacency = {}
    for edge in graph['edges']:
        adjacency.setdefault(edge['from'], []).append(edge)
    queue = []
    distances = {}
    for identifier, key in graph['nodes'].items():
        if find_widget(key, current_widgets):
            distances[identifier] = 0
            heapq.heappush(queue, (0, identifier))
    previous = {}
    target = node_id(target_key)
    while queue:
        distance, identifier = heapq.heappop(queue)
        if distance != distances[identifier]:
            continue
        if identifier == target:
            path = []
            while identifier in previous:
                edge = previous[identifier]
                path.append(edge)
                identifier = edge['from']
            return list(reversed(path))
        for edge in adjacency.get(identifier, []):
            next_distance = distance + 1
            if next_distance < distances.get(edge['to'], float('inf')):
                distances[edge['to']] = next_distance
                previous[edge['to']] = edge
                heapq.heappush(queue, (next_distance, edge['to']))
    raise ValueError('WIG 中没有从当前 UI 到活动起点控件的路径，请先补充导航录制。')


def load_trace(path):
    data = read_json(path)
    return data['wig']['trace'] if 'wig' in data else data


def main():
    parser = argparse.ArgumentParser(description='新增 WIG：将完整录制切分为活动轨迹，WIG 保留完整导航知识。')
    parser.add_argument('source')
    parser.add_argument('--start', type=int, required=True, help='从 0 开始的操作位置')
    parser.add_argument('--end', type=int, required=True, help='包含此位置的操作')
    parser.add_argument('--label', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if Path(args.source).resolve() == Path(args.output).resolve():
        parser.error('活动输出必须使用新文件，以保留完整录制。')
    write_json(args.output, split_trace(load_trace(args.source), args.start, args.end, args.label))
    print('活动轨迹已保存：', args.output)


if __name__ == '__main__':
    main()

