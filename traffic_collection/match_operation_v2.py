import datetime
import subprocess
import time
import threading
import numpy as np
import uiautomator2 as u2
from uiautomator2 import Direction
from os.path import exists
from paddleocr import PaddleOCR
from PIL import Image
from threading import Thread
import operate_devices
import get_app_info
import os
import json
import tkinter as tk
from tkinter import simpledialog
import glob

import wig
wig_recording = wig.Recording()
get_app_info.wig_recorded_pages_only = True


# device_name = r'1A121FDF600B71'
# device_name = 'FA8361A00273'
# device_name = "2dbb8d16"
# device_name = 'RFCW21JXNFF'  
device_name = "77b7048e"  

d = u2.connect(device_name)

app_name = "com.worldtabletennis.androidapp"


sequence_index = 2
# user 为0时是训练集用户
user = 2

# 全局停止标志和开始标志
stop_flag = False
start_flag = False
start_time = None  # 记录开始时间

# 键盘监听线程：检测用户输入 'q' 后退出程序，或输入 's' 开始记录时间
def keyboard_listener():
    global stop_flag, start_flag, sequence_start_time
    while True:
        user_input = input("请按 's' 开始记录程序开始时间，按 'q' 后回车退出程序：")
        if user_input.lower() == 'q':
            stop_flag = True
            print("检测到退出指令，程序即将退出……")
            break
        elif user_input.lower() == 's' and not start_flag:
            # 记录程序开始的绝对时间
            start_flag = True
            sequence_start_time = datetime.datetime.now()
            print(f"程序开始时间：{sequence_start_time}")

# 事件名称映射表（仅采集部分触摸相关事件）
my_event_table = {
    'ABS_MT_POSITION_X': 'x',
    'ABS_MT_POSITION_Y': 'y',
    'ABS_MT_PRESSURE': 'p',
    'BTN_TOUCH': 'b'
}

page_list = []   # 用于记录实时页面信息（用于匹配操作时的页面）
index_list = []  # 记录截图的索引

global pages, page_index, operations, operations_index
pages = {}       # 记录页面信息
operations = {}  # 记录用户操作（点击、滑动、输入、搜索）
page_index = 0
operations_index = 0

# 用于合并连续输入操作的全局变量，记录上一次输入操作的索引
last_input_op_index = None

# 扩充输入法包列表（注意预制的搜索键区域也包含这些包）
keyboard_package = [
    'com.google.android.inputmethod.latin',
    'com.sohu.inputmethod.sogou.xiaomi',
    'com.samsung.android.honeyboard'
    'com.baidu.input_huawei',
    'com.huawei.secime'
]



# 获取设备参数（如屏幕分辨率、坐标最大值等）
x_pixel_num, y_pixel_num, x_max, y_max = operate_devices.get_device_parameter(device_name)

def get_event():
    """
    通过 adb getevent 监听触摸事件，将事件记录传给 get_operation() 处理
    """
    cmd = 'adb -s ' + device_name + ' exec-out "getevent -l"'
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print('Get event', flush=True)
        records = []
        process_thread = threading.Thread(target=get_operation, args=(records,))
        process_thread.start()
        while not stop_flag:
            output = proc.stdout.readline()
            if stop_flag:
                break
            if proc.poll() is not None:
                break
            if output:
                output = output.decode()
                strs = output.strip().split(' ')
                strs = list(filter(lambda x: x != '', strs))
                if not my_event_table.__contains__(strs[-2]):
                    continue
                tag = my_event_table[strs[-2]]
                arrival_time = (datetime.datetime.now() - my_start_time).total_seconds()
                if tag != 'b':
                    record = [arrival_time, tag, int(strs[-1], 16)]
                else:
                    record = [arrival_time, tag, strs[-1]]
                records.append(record)
                # print("!!", record)
            
        proc.terminate()
    except Exception as exc:
        print(exc)

def get_operation(records):
    """
    持续解析 adb 事件记录，根据时间间隔和事件结束条件，
    将一段事件序列传给 parse_operation() 进行操作解析。
    """
    delay_threshold = 5
    while not stop_flag:
        if len(records) == 0:
            time.sleep(0.1)
            continue
        current_time = (datetime.datetime.now() - my_start_time).total_seconds()
        # 如果事件间隔超过阈值，则认为操作结束
        if current_time - records[-1][0] > delay_threshold:
            operation = records[:]
            records.clear()
            parse_operation(operation)
        # 如果最后一个事件是压力为0（结束滑动）的标志
        elif records[-1][1] == 'p' and records[-1][2] == 0:
            operation = records[:]
            records.clear()
            parse_operation(operation)
            print("PPPPPPPPPPPPPPPPP")
        # 如果最后一个事件为点击 UP，则认为操作结束
        elif records[-1][1] == 'b' and records[-1][2] == 'UP':
            print("BBBBBBBBBBBBBBBBB")
            operation = records[:]
            records.clear()
            parse_operation(operation)
        else:
            time.sleep(0.01)

def match_view_and_event():
    """
    持续获取手机 UI 页面信息，用于匹配操作时的页面背景信息。
    同时启动事件监听线程。
    """
    delay_threshold = 5
    global pages, page_index, operations, operations_index
    first_time = (datetime.datetime.now() - my_start_time).total_seconds()
    ui_list, page_ID, package_set = get_app_info.get_views(d, app_name, y_pixel_num, -1)
    wig_recording.observe(d, app_name,
                          (datetime.datetime.now() - my_start_time).total_seconds(), 'initial')
    pages[page_index] = {
        "time": first_time,
        "key": page_ID,
    }
    page_index += 1

    event_thread = threading.Thread(target=get_event)
    event_thread.start()

    index = 0
    while not stop_flag:
        ui_time = (datetime.datetime.now() - my_start_time).total_seconds()
        # print("?????????????", get_app_info.get_views(d, app_name, y_pixel_num, index))
        ui_list, page_ID, package_set = get_app_info.get_views(d, app_name, y_pixel_num, index)
        wig_recording.observe(d, app_name,
                              (datetime.datetime.now() - my_start_time).total_seconds(), index)
        if ui_list is None:
            continue
        page_list.append([ui_time, ui_list, page_ID, package_set, index])
        index += 1
        # 删除超过阈值的旧页面记录
        while page_list and ui_time - page_list[0][0] > delay_threshold:
            del page_list[0]
        time.sleep(0.1)

def find_input_field(ui_list):
    """
    在给定的 UI 控件列表中查找输入框控件，
    判定依据通常是控件的 class 属性包含 "EditText"。
    返回匹配到的控件 (widget_key, widget_bound)，如果未找到则返回 None。
    """
    for widget in ui_list:
        widget_key, widget_bound = widget
        # 假设 widget_key[0][2] 为控件的类名
        if widget_key[2] == 'android.widget.EditText' and widget_key[5] == True:
            return widget
        if "EditText" in widget_key[2] and widget_key[5] == True:
            return widget
        elif widget_key[5] == True:
            return widget                   
    return None

def parse_operation(operation):
    """
    解析一段事件序列，判断操作类型（点击、滑动、输入或搜索）并记录相应信息：
      1. 对于滑动操作，记录起点与终点的归一化坐标（[0,1]范围）。
      2. 对于输入操作，连续输入合并为一条记录，更新输入文本和时间戳。
      3. 新增搜索操作：如果在输入法界面中点击到预制的“搜索”键区域，则标记为搜索操作。
    """
    global pages, page_index, operations, operations_index, last_input_op_index
    # mutation_label = get_mutation_label()
     # 如果有页面记录，则取最新页面作为当前页面
    if len(page_list) != 0:
        current_time = page_list[-1][0]
        current_page = page_list[-1][1][:]
        current_page_ID = page_list[-1][2][:]
        current_package_set = page_list[-1][3][:]
        current_index = page_list[-1][4]
        index_list.append(current_index)
        pages[page_index] = {
            "time": current_time,
            "key": current_page_ID,
        }
        page_index += 1
        print("当前页面 package_set:", current_package_set, "index:", current_index)
    else:
        return

    # 删除无效截图（删除 index_list 中未记录的截图）
    delete_index = []
    for i in range(0, index_list[-1] + 1, 1):
        if i not in index_list:
            delete_index.append(i)
    operate_devices.delete_specified_jpg_in_folder('./'+ app_name + '/img', delete_index)

    p_list = list(filter(lambda x: x[1] == 'p', operation))
    if len(p_list) < 1 or p_list[0][2] == 0:
        return

    # 解析 x 和 y 坐标采样数据
    x_list = list(filter(lambda x: x[1] == 'x', operation))
    y_list = list(filter(lambda x: x[1] == 'y', operation))
    point_table = {}
    for x in x_list:
        point_table[x[0]] = [x[0], x[-1]]
    for y in y_list:
        time_key = y[0]
        if time_key not in point_table:
            continue
        point_table[time_key].append(y[-1])
    points = []
    for time_key in point_table.keys():
        if len(point_table[time_key]) == 3:
            points.append(point_table[time_key])
    points = sorted(points, key=lambda x: x[0])
    if len(points) == 0:
        return
    operation_time = points[0][0]
    # 提取原始 x, y 数据
    points = [[x[1], x[2]] for x in points]
    # 转换为实际设备坐标（保留1位小数）
    points = list(map(lambda x: [round(x[0] * x_pixel_num / x_max, 1), round(x[1] * y_pixel_num / y_max, 1)], points))
    points = np.array(points).reshape((-1, 2))
    print("事件采样点：", points)
    max_bound = np.max(points, axis=0).tolist()
    min_bound = np.min(points, axis=0).tolist()
    operation_center = np.median(points, axis=0).tolist()

    click_threshold_x = 0.03
    click_threshold_y = 0.05

    # 判断操作类型：点击或滑动（并根据手势方向判断滑动方向）
    if max_bound[0] - min_bound[0] < x_pixel_num * click_threshold_x and \
       max_bound[1] - min_bound[1] < y_pixel_num * click_threshold_y:
        operation_type = 'click'
    elif np.abs(points[-1][1] - points[0][1]) >= np.abs(points[-1][0] - points[0][0]):
        operation_type = 'swipe_down' if points[-1][1] - points[0][1] > 0 else 'swipe_up'
    else:
        operation_type = 'swipe_right' if points[-1][0] - points[0][0] > 0 else 'swipe_left'
    print("操作类型：", operation_type)

    # 根据操作中心匹配当前页面中的控件
    hit_widget_list = []
    widget_counter = 0
    for widget in current_page:
        widget_bound = widget[1]
        if widget_bound[0] <= operation_center[0] <= widget_bound[1] and \
           widget_bound[2] <= operation_center[1] <= widget_bound[3]:
            widget_size = (widget_bound[1] - widget_bound[0]) * (widget_bound[3] - widget_bound[2])
            widget_size = widget_size - widget_counter * 0.000001
            widget_counter += 1
            hit_widget_list.append([widget_size, widget])

    if 'com.google.android.inputmethod.latin' in current_package_set or \
       any(pkg in current_package_set for pkg in keyboard_package):
        print("检测到输入法界面")

    # ----- 处理操作 -----
    if operation_type == 'click':
        if len(hit_widget_list) == 0:
            print("无法识别控件, 坐标：", points)
            # 记录归一化的点击坐标（转换为[0,1]区间）
            x_norm = int(points[0][0]) / x_pixel_num
            y_norm = int(points[0][1]) / x_pixel_num
            print("归一化后坐标：", [x_norm, y_norm])
            operations[operations_index] = {
                "timestamp": operation_time,
                "operation_type": 'click',
                "is_widget_gotten": False,
                "click_position": [x_norm, y_norm]
                # "mutation": mutation_label
            }
            operations_index += 1
            last_input_op_index = None
        else:
            hit_widget_list = sorted(hit_widget_list, key=lambda x: x[0])
            hit_widget = hit_widget_list[0][1]
            hit_widget_key = hit_widget[0]
            print(hit_widget_key)
            hit_widget_position = hit_widget[1]
            hit_widget_package_name = hit_widget_key[0]
            print("控件位置:", hit_widget_position)
            print("package_name:", hit_widget_package_name)
            if user == 0 and not get_app_info.wig_recorded_pages_only: # 训练集才保存图片
                operate_devices.save_widget_image_v2(str(current_index), hit_widget_position, app_name, sequence_index)
            # 如果点击的控件属于输入法，则进一步判断是否为搜索操作或输入操作
            if hit_widget_package_name in keyboard_package:
                # 预制搜索键区域（数值为实际像素坐标范围）
                my_enter_bound_table = {
                    'com.baidu.input_huawei': [0.826 * x_pixel_num, 0.977 * x_pixel_num, 0.936 * y_pixel_num, 0.99 * y_pixel_num],
                    'com.huawei.secime': [0.826 * x_pixel_num, 0.977 * x_pixel_num, 0.936 * y_pixel_num, 0.99 * y_pixel_num],
                    'com.google.android.inputmethod.latin': [0.852 * x_pixel_num, 0.998 * x_pixel_num, 0.854 * y_pixel_num, 0.931 * y_pixel_num],
                    'com.sohu.inputmethod.sogou.xiaomi': [0.875 * x_pixel_num, 0.974 * x_pixel_num, 0.885 * y_pixel_num, 0.934 * y_pixel_num],
                    'com.samsung.android.honeyboard':[0.853 * x_pixel_num, 0.97 * x_pixel_num, 0.878 * y_pixel_num, 0.92 * y_pixel_num]
                }
                # 如果当前输入法预置了搜索键区域，则判断中心是否在该区域内
                if hit_widget_package_name in my_enter_bound_table:
                    bounds = my_enter_bound_table[hit_widget_package_name]  # [left, right, top, bottom]
                    if bounds[0] <= int(points[0][0]) <= bounds[1] and bounds[2] <= int(points[0][1]) <= bounds[3]:
                        print("检测到搜索操作")
                        print("Search")
                        operations[operations_index] = {
                            "timestamp": operation_time,
                            "operation_type": 'search',
                            "widget_key": hit_widget_key
                            # "mutation": mutation_label
                        }
                        operations_index += 1
                        
                    else:
                        try:
                            # 这里在输入操作时，我们希望记录输入框的 key，而非键盘按键的 key
                            # 尝试在当前页面中查找输入框（通常 class 包含 "EditText"）
                            input_widget = find_input_field(current_page)
                            if input_widget is not None:
                                input_widget_key = input_widget[0]
                            else:
                                print("**************识别不到输入框****************")
                                input_widget_key = hit_widget_key
                            input_text = get_app_info.get_input_text_v2(d)
                            print("@@@input:", input_text)
                            if last_input_op_index is not None:
                                prev_op = operations.get(last_input_op_index)
                                print("###################", prev_op)
                                if prev_op and prev_op["operation_type"] == "input" and prev_op["widget_key"] == input_widget_key:
                                    # 更新记录
                                    prev_op["timestamp"] = operation_time
                                    prev_op["input_text"] = input_text
                                else:
                                    # 新建输入操作记录
                                    operations[operations_index] = {
                                        "timestamp": operation_time,
                                        "operation_type": 'input',
                                        "widget_key": input_widget_key,
                                        "input_text": input_text
                                        # "mutation": mutation_label
                                    }
                                    last_input_op_index = operations_index
                                    operations_index += 1
                            else:
                                operations[operations_index] = {
                                    "timestamp": operation_time,
                                    "operation_type": 'input',
                                    "widget_key": input_widget_key,
                                    "input_text": input_text
                                    # "mutation": mutation_label
                                }
                                last_input_op_index = operations_index
                                operations_index += 1
                        except Exception as e:
                            print("获取输入文本时出现异常：", e)
                else:
                    # 如果当前输入法未预置搜索键区域，则采用页面变化判断
                    time.sleep(0.5)
                    ui_list_new, page_ID_new, package_set_new = get_app_info.get_views(d, app_name, y_pixel_num, -1)
                    if not any(pkg in package_set_new for pkg in keyboard_package):
                        print("检测到搜索操作（页面变化判断）")
                        operations[operations_index] = {
                            "timestamp": operation_time,
                            "operation_type": 'search',
                            "widget_key": hit_widget_key
                            # "mutation": mutation_label
                        }
                        operations_index += 1
                        last_input_op_index = None
                    else:
                        try:
                            # 同样，记录输入操作时使用输入框的 key信息
                            input_widget = find_input_field(current_page)
                            if input_widget is not None:
                                input_widget_key = input_widget[0]
                            else:
                                print("WARNING!!!找不到输入框")
                                input_widget_key = hit_widget_key
                            input_text = get_app_info.get_input_text_v2(d)
                            print("@@@input:", input_text)
                            if (last_input_op_index is not None and 
                                operations[last_input_op_index]["operation_type"] == "input" and 
                                operations[last_input_op_index]["widget_key"] == input_widget_key):
                                operations[last_input_op_index]["timestamp"] = operation_time
                                operations[last_input_op_index]["input_text"] = input_text
                            else:
                                operations[operations_index] = {
                                    "timestamp": operation_time,
                                    "operation_type": 'input',
                                    "widget_key": input_widget_key,
                                    "input_text": input_text
                                    # "mutation": mutation_label
                                }
                                last_input_op_index = operations_index
                                operations_index += 1
                        except Exception as e:
                            print("获取输入文本时出现异常：", e)
            else:
                operations[operations_index] = {
                    "timestamp": operation_time,
                    "operation_type": 'click',
                    "is_widget_gotten": True,
                    "widget_key": hit_widget_key
                    # "mutation": mutation_label
                }
                operations_index += 1
                last_input_op_index = None

    elif operation_type in ['swipe_up', 'swipe_down', 'swipe_left', 'swipe_right']:
        if any(pkg in current_package_set for pkg in keyboard_package):
            print("该操作不符合要求已忽略！！")
            return
        # # 处理滑动操作，记录归一化起止坐标
        start_point = [round(points[0][0] / x_pixel_num, 3), round(points[0][1] / y_pixel_num, 3)]
        end_point = [round(points[-1][0] / x_pixel_num, 3), round(points[-1][1] / y_pixel_num, 3)]
        
        
        
        record = {
            "timestamp": operation_time,
            "operation_type": operation_type,
            "start_point": start_point,
            "end_point": end_point
            # "mutation": mutation_label
        }
        page = next((p for p in reversed(wig_recording.snapshots)
                     if 0 <= operation_time - p['time'] <= 5), None)
        if page:
            candidates = []
            for widget in page['widgets']:
                left, top, right, bottom = widget['bounds']
                if (widget['scrollable'] and left <= min_bound[0] and max_bound[0] <= right
                        and top <= min_bound[1] and max_bound[1] <= bottom):
                    candidates.append(widget)
            if candidates:
                target = max(candidates, key=lambda w: len(w['key']))
                key = target['key']
                path = ''.join("/*[@class='%s' and @index='%s']" % (part[1], part[2])
                               for part in reversed(key))
                record['widget_key'] = [key[0][0], key[0][3], key[0][1], True, path, target['focused']]
                record['wig_key'] = key

        operations[operations_index] = record
        operations_index += 1
        last_input_op_index = None

    recording_name = app_name + '_' + str(sequence_index)
    if user != 0:
        recording_name += '_user' + str(user)
    image_folder = os.path.join('img', app_name, recording_name)
    annotation_folder = os.path.join('img_specific', app_name, recording_name) if user == 0 else None
    wig_recording.save_actions(d, current_index, operations, image_folder,
                               annotation_folder, current_page)

    print("目前记录的操作数：", len(operations))
    print("目前记录的页面数：", len(pages))
    return

def save_dicts_to_json(operations, pages, filename, filepath):
    """
    将操作记录和页面记录保存为 JSON 文件
    """
    full_path = os.path.join(filepath, filename)
    data = {"operations": operations, "page": pages}
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print("数据已保存到", full_path)

    wig_recording.save(full_path, app_name, d,
                       (datetime.datetime.now() - my_start_time).total_seconds())

if __name__ == '__main__':

    if user != 0 :
        folder = './img_specific/' + app_name + '/test/' + str(sequence_index) + '/'
        print(folder)
    else:
        folder = './img_specific/' + app_name + '/' + str(sequence_index) + '/'

    # 核心单行代码：
    [os.remove(f) for f in glob.glob(os.path.join(folder, '*')) if os.path.isfile(f)]

    my_start_time = datetime.datetime.now()
    # 开启键盘监听线程
    keyboard_thread = threading.Thread(target=keyboard_listener)
    keyboard_thread.daemon = True
    keyboard_thread.start()
    # 开始采集 UI 和事件（内部循环直到 stop_flag 为 True）
    match_view_and_event()
    # 退出前保存数据
    if user == 0:
        save_dicts_to_json(operations, pages, app_name + "_" + str(sequence_index) + ".json", "./recorded_path/")
    else:
        save_dicts_to_json(operations, pages, app_name + "_" + str(sequence_index) + '_user' + str(user) + ".json", "./recorded_path/")
    # start_point = sequence_start_time - my_start_time
    # print("!!!!", start_point)
