
import argparse
from contextlib import suppress
import json
from pathlib import Path
import shlex
import struct
import subprocess
import time
import uuid

import wig


class AdbDevice:
    def __init__(self, serial, adb='adb'):
        self.serial = serial
        self.adb = adb
        self.capture = None
        self.remote_capture = None

    def command(self, *arguments, timeout=30):
        result = subprocess.run([self.adb, '-s', self.serial, *arguments],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=timeout, check=True)
        return result.stdout.decode('utf-8', errors='replace')


    def root(self, script):
        return self.command('shell', 'su -c ' + shlex.quote(script))


    def widgets(self, app_name):
        path = '/sdcard/raff_wig_ui_' + self.serial + '.xml'
        self.command('shell', 'uiautomator', 'dump', path)
        xml = self.command('shell', 'cat', path)
        return wig.widgets_from_xml(xml, app_name)

    def launch(self, app_name):
        self.close(app_name)
        self.command('shell', 'monkey', '-p', app_name, '-c',
                     'android.intent.category.LAUNCHER', '1')

    def close(self, app_name):
        self.command('shell', 'am', 'force-stop', app_name)

    def perform(self, operation, found):
        kind = operation['operation_type']
        left, top, right, bottom = found['bounds']
        x, y = (left + right) // 2, (top + bottom) // 2
        if kind == 'click':
            self.command('shell', 'input', 'tap', str(x), str(y))
        elif kind == 'input':
            # 优先使用原工程的 UiAutomator2，便于中文输入且避免误选其它 EditText。
            import uiautomator2 as u2
            device = u2.connect(self.serial)
            device.click(x, y)
            device.send_keys(operation.get('input_text', ''), clear=True)
            device.set_fastinput_ime(False)
        elif kind in ('search', 'submit'):
            self.command('shell', 'input', 'keyevent', '66')
        elif kind.startswith('swipe_'):
            if not found.get('scrollable'):
                raise ValueError('Scroll 的目标控件不是可滚动容器。')
            middle_x, middle_y = x, y
            if kind in ('swipe_up', 'swipe_down'):
                start = (middle_x, top + (bottom-top) * 0.8)
                end = (middle_x, top + (bottom-top) * 0.2)
                if kind == 'swipe_down':
                    start, end = end, start
            elif kind in ('swipe_left', 'swipe_right'):
                start = (left + (right-left) * 0.8, middle_y)
                end = (left + (right-left) * 0.2, middle_y)
                if kind == 'swipe_right':
                    start, end = end, start
            else:
                raise ValueError('不支持的滑动方向：' + kind)
            self.command('shell', 'input', 'swipe',
                         *[str(int(n)) for n in (*start, *end)], '500')
        else:
            raise ValueError('不支持的操作类型：' + kind)

    def start_capture(self, name):
 
        tcpdump = self.root('command -v tcpdump').strip()
        if not tcpdump.startswith('/') or '\n' in tcpdump:
            raise RuntimeError('root 环境中找不到可执行的 tcpdump：' + tcpdump)
        token = uuid.uuid4().hex
        self.remote_capture = '/sdcard/raff_wig_' + token + '.pcap'
        self.remote_pid = '/data/local/tmp/raff_wig_' + token + '.pid'
        script = ('echo $$ > ' + shlex.quote(self.remote_pid)
                  + '; exec ' + shlex.quote(tcpdump)
                  + ' -i any -U -s 0 -w ' + shlex.quote(self.remote_capture))
        self.capture = subprocess.Popen(
            [self.adb, '-s', self.serial, 'shell', 'su -c ' + shlex.quote(script)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
      
        try:
            time.sleep(0.5)
            if self.capture.poll() is not None:
                raise RuntimeError(self.capture.stderr.read().decode('utf-8', errors='replace'))
            # 已有 PID 且 PCAP 文件存在，才允许执行活动动作。
            self.root('kill -0 $(cat ' + shlex.quote(self.remote_pid)
                      + ') && test -f ' + shlex.quote(self.remote_capture))
        except BaseException:
           
            with suppress(Exception):
                self.stop_capture(None)
            raise

    def stop_capture(self, target):
        if self.capture is None:
            return
        process = self.capture
        try:
        
            if process.poll() is None:
                self.root('pid=$(cat ' + shlex.quote(self.remote_pid) + ' 2>/dev/null); '
                          'if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; '
                          'then kill -2 "$pid"; fi')
           
            process.wait(timeout=10)
            if target:
                self.command('pull', self.remote_capture, str(target))
                # 普通 PCAP 至少要包含一条完整包记录，空头文件不能算成功样本。
                with open(target, 'rb') as f:
                    header = f.read(24)
                    packet = f.read(16)
                    if len(header) != 24 or len(packet) != 16:
                        raise RuntimeError('PCAP 没有数据包。')
                    endian = '<' if header[:4] in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1') else '>'
                    included = struct.unpack(endian + 'IIII', packet)[2]
                    if len(f.read(included)) != included:
                        raise RuntimeError('PCAP 首个数据包不完整。')
        finally:
          
            if process.poll() is None:
                with suppress(Exception):
                    self.root('pid=$(cat ' + shlex.quote(self.remote_pid) + ' 2>/dev/null); '
                              'if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; '
                              'then kill -15 "$pid"; fi')
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
            process.stderr.close()
            self.capture = None
            with suppress(Exception):
                self.root('rm -f ' + shlex.quote(self.remote_capture)
                          + ' ' + shlex.quote(self.remote_pid))
         


def wait_widget(device, app_name, key, timeout):
    deadline = time.monotonic() + timeout
    while True:
        found = wig.find_widget(key, device.widgets(app_name))
        if found:
            return found
        if time.monotonic() >= deadline:
            raise ValueError('当前页面找不到要求的控件，回放终止。')
        time.sleep(0.25)


def replay(device, graph, trace, output_folder, tail_seconds=2, ui_timeout=15,
           *, sample_name=None, log_folder=None, prepare_operation=None):
    operations = trace['operations']
    if not operations or any(not operation.get('wig_key') for operation in operations):
        raise ValueError('轨迹为空或有操作缺少 WIG 控件，请补充录制。')
    app_name = trace['app_name']
    if graph['app_name'] != app_name:
        raise ValueError('轨迹与 WIG 的 App 包名不同。')
    target_key = operations[0]['wig_key']
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
  
    name = sample_name or (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    log_folder = Path(log_folder) if log_folder is not None else output_folder
    log_folder.mkdir(parents=True, exist_ok=True)
    pcap = output_folder / (name + '.pcap')
    log = {'app_name': app_name, 'device': device.serial, 'label': trace['label'],
           'source_file': trace['source_file'], 'navigation_indices': [], 'events': []}
    capturing = False
    try:
        device.launch(app_name)
        deadline = time.monotonic() + ui_timeout
        current = device.widgets(app_name)
        while not current and time.monotonic() < deadline:
            time.sleep(0.25)
            current = device.widgets(app_name)
        path = wig.shortest_path(graph, current, target_key)
        for edge in path:
            operation = edge['operation']
            found = wait_widget(device, app_name, operation['wig_key'], ui_timeout)
            device.perform(operation, found)
            log['navigation_indices'].append(operation['source_index'])
            log['events'].append({'phase': 'navigation', 'time': time.time(),
                                  'operation': operation})
            wait_widget(device, app_name, graph['nodes'][edge['to']], ui_timeout)
        # 抓包边界：导航完全结束，首控件再次验证成功后才启动 tcpdump。
        wait_widget(device, app_name, target_key, ui_timeout)
        log['calibrated_at'] = time.time()
        device.start_capture(name)
        capturing = True
        log['capture_started_at'] = time.time()
        first_timestamp = operations[0]['timestamp']
        replay_start = None
        replay_start_wall = None
        for operation in operations:
            # 先查询目标控件，其耗时占用原录制的等待间隔。
            found = wait_widget(device, app_name, operation['wig_key'], ui_timeout)
            if prepare_operation is not None:
                found = prepare_operation(operation, found)
            if replay_start is None:
                replay_start = time.monotonic()
                replay_start_wall = time.time()
            recorded_offset = operation['timestamp'] - first_timestamp
            target_time = replay_start + recorded_offset
            remaining = target_time - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            started_monotonic = time.monotonic()
            started_at = time.time()
            device.perform(operation, found)
            finished_at = time.time()
            # time 保留原来的动作完成时间含义，新增字段用于检查实际启动时序。
            log['events'].append({'phase': 'activity', 'time': finished_at,
                                  'scheduled_at': replay_start_wall + recorded_offset,
                                  'started_at': started_at, 'finished_at': finished_at,
                                  'scheduled_offset_seconds': recorded_offset,
                                  'actual_offset_seconds': started_monotonic - replay_start,
                                  'delay_seconds': max(0, started_monotonic - target_time),
                                  'operation': operation})
        time.sleep(tail_seconds)
        # 最后一个动作的服务器响应留在可配置的尾部等待时间内。
        capturing = False
        device.stop_capture(pcap)
        log['capture_stopped_at'] = time.time()
        log['pcap'] = str(pcap.resolve())
        wig.write_json(log_folder / (name + '.json'), log)
        return log
    except BaseException:
        if capturing:
            device.stop_capture(None)
        pcap.unlink(missing_ok=True)
        raise
    finally:
        device.close(app_name)


def main():
    parser = argparse.ArgumentParser(description='新增 WIG：启动 App → 校准起点 → 抓包回放 → 停止抓包。')
    parser.add_argument('trace', help='原录制器新增 wig 字段的 JSON，或者切分后的活动 JSON')
    parser.add_argument('--device', required=True)
    parser.add_argument('--adb', default='adb')
    parser.add_argument('--output', default='wig_capture')
    parser.add_argument('--tail-seconds', type=float, default=2)
    parser.add_argument('--ui-timeout', type=float, default=15)
    args = parser.parse_args()
    if args.tail_seconds < 0 or args.ui_timeout < 0:
        parser.error('等待时间必须大于或等于 0。')
    trace = wig.load_trace(args.trace)
    graph = wig.read_json(trace['graph_file'])
    result = replay(AdbDevice(args.device, args.adb), graph, trace, args.output,
                    args.tail_seconds, args.ui_timeout)
    print('新增 WIG 回放成功，导航操作数：', len(result['navigation_indices']))
    print('PCAP：', result['pcap'])
    delays = [event['delay_seconds'] for event in result['events'] if event['phase'] == 'activity']
    print('最大动作调度延迟：%.3f 秒' % max(delays))


if __name__ == '__main__':
    main()

