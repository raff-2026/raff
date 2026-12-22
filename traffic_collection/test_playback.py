
import json
import time
import uiautomator2 as u2
import os
import subprocess
import glob
import random
import datetime

import get_app_info
import operate_devices
import spark_api
import math


import re
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
import similar_controls

# 设备连接及参数初始化
# device_name = 'FA8361A00273'  # pixel2
# device_name = '1A121FDF600B71'    # pixel6
# device_name = '2dbb8d16'     # mi 8
# device_name = '77b7048e'     # mi 11
device_name = 'RFCW21JXNFF'   # s23
# 回放次数

train_epoch = 30
test_epoch = 10
# 全局变异参数：1代表变异；0代表不变异
global_mutation_enabled = 1
is_input_list = 1


app_name = "com.worldtabletennis.androidapp"



import experiment_wig
experiment_wig.prepare(globals(), 'data_plus')

input_path = './input/'+ app_name + '.txt'

try:
    # 打开并读取文件中的所有行
    with open(input_path, 'r') as f:
        # f.read().splitlines() 会读取整个文件并按行分割成一个列表
        input_lines = f.read().splitlines()
except FileNotFoundError:
    print(f"错误: 文件 '{input_path}' 未找到。")
    lines = ['']

d = u2.connect(device_name)
x_pixel_num, y_pixel_num, x_max, y_max = operate_devices.get_device_parameter(device_name)

# 全局变量
recorded_pages = []
recorded_operations = []
pages = {}
operations = {}
page_index = 0
operations_index = 0
page_list = []
index_list = []
last_input_op_index = None

keyboard_package = [
    'com.google.android.inputmethod.latin',
    'com.sohu.inputmethod.sogou.xiaomi',
    'com.baidu.input_huawei',
    'com.huawei.secime',
    'com.samsung.android.honeyboard'
]
search_bound_table = {}
search_bound_table['com.google.android.inputmethod.latin'] = [0.9217, 0.2266]
search_bound_table['com.sohu.inputmethod.sogou.xiaomi'] = [0.93, 0.188]
search_bound_table['com.samsung.android.honeyboard'] = [0.93, 0.2]


input_candidates = {}



def tokenize_page_key(page_key):
    if isinstance(page_key, list):
        return set(map(str, page_key))
    elif isinstance(page_key, str):
        return set(page_key.split())
    else:
        return set()

def close_and_restart_app(app_name):
    print("正在关闭所有应用...")
    subprocess.run(['adb', '-s', device_name, 'shell', 'am', 'force-stop', app_name])
    time.sleep(1)
    print("重启 " + app_name + " 应用...")
    d.app_start(app_name, use_monkey=True)

def find_input_widget(ui_list):
    for widget in ui_list:
        widget_key, _ = widget
        if widget_key[2] == 'android.widget.EditText':
            return widget
    return None

def find_widget_in_page_v1(recorded_widget_key, ui_list):
    if recorded_widget_key is None:
        return None
    best_match = None
    for widget in ui_list:
        widget_key, widget_bound = widget
        if (widget_key[0] != recorded_widget_key[0]
            or widget_key[1] != recorded_widget_key[1]
            or widget_key[2] != recorded_widget_key[2]):
            continue
        match_count = sum(1 for a, b in zip(recorded_widget_key[4], widget_key[4]) if a == b)
        if match_count == len(recorded_widget_key[4]):
            best_match = widget
    return best_match



def find_widget_in_page_v2(recorded_widget_key, ui_list):
    if recorded_widget_key is None:
        return None
    best_match = None
    best_match_count = 0
    # 获取录制控件的 XPath 字符串并拆分为各字段（过滤掉空字符串）
    rec_xpath = recorded_widget_key[4]
    rec_tokens = [token for token in rec_xpath.split("/*") if token.strip()]
    
    for widget in ui_list:
        # 这里锁定控件增加一个特殊的选择：如果resourceID和ClassName一样，则直接锁定
        # if widget[0][1] == recorded_widget_key[1] and widget[0][2] == recorded_widget_key[2] and recorded_widget_key[1] != '':
        #     print("ResourceID YES!!!!!")
        #     return widget
        # 接下来匹配Xpath
        widget_key, widget_bound = widget
        cand_xpath = widget_key[4]
        cand_tokens = [token for token in cand_xpath.split("/*") if token.strip()]
        
        # 从后向前逐个字段比较
        match_count = 0
        if len(rec_tokens) == len(cand_tokens):
            for i in range(1, min(len(rec_tokens), len(cand_tokens)) + 1):
                if rec_tokens[-i] == cand_tokens[-i]:
                    match_count += 1
                else:
                    continue
        
        # 如果连续匹配的字段数超过当前最好，并且超过录制 XPath 字段数的一半，就更新最佳匹配
        if match_count > best_match_count and match_count > (len(rec_tokens) * 0.8):
            best_match = widget
            best_match_count = match_count
            
    return best_match


def find_widget_in_page_v3(recorded_widget_key, ui_list, n=1):
    if recorded_widget_key is None:
        return None
    candidates = []
    for widget in ui_list:
        widget_key, widget_bound = widget
        if (widget_key[0] != recorded_widget_key[0]
            or widget_key[1] != recorded_widget_key[1]
            or widget_key[2] != recorded_widget_key[2]):
            continue
        match_count = sum(1 for a, b in zip(recorded_widget_key[4], widget_key[4]) if a == b)
        if match_count > (len(recorded_widget_key[4]) * 0.8):
            candidates.append((widget, match_count))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    top_candidates = candidates[:n]
    chosen_widget, _ = random.choice(top_candidates)
    return chosen_widget

def start_tcpdump(iteration, json_filename):
    ts = int(time.time() * 1000)
    pcap_name = f"{json_filename}_{ts}.pcap"
    # pcap_name = f"{json_filename}_iter_{iteration}.pcap"
    remote_path = f"/sdcard/{pcap_name}"
    cmd = f'adb -s {device_name} shell su -c "tcpdump -w {remote_path}"'
    print("启动 tcpdump: ", cmd)
    tcpdump_proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    # 等待2秒，确保进程有时间启动
    time.sleep(1)
    
    # 检查进程状态
    ret = tcpdump_proc.poll()
    if ret is None:
        print("tcpdump 进程正在运行")
    else:
        stdout, stderr = tcpdump_proc.communicate()
        print("tcpdump 启动失败，返回码：", ret)
        print("错误信息：", stderr.decode('utf-8'))
    return tcpdump_proc, remote_path, ts

def stop_tcpdump(tcpdump_proc, remote_path):
    subprocess.run(f'adb -s {device_name} shell su -c "pkill tcpdump"', shell=True)
    tcpdump_proc.terminate()
    tcpdump_proc.wait()
    if 'user3' in json_filename:
        path = "./data_plus/test_data/pcap_data/" + device_name + "/" + app_name + "/" + json_filename
    else:
        path = "./data_plus/train_data/pcap_data/" + device_name + "/" + app_name + "/" + json_filename
    if not os.path.exists(path):
        os.makedirs(path)
    local_path = os.path.join(path, os.path.basename(remote_path))
    subprocess.run(f'adb -s {device_name} pull {remote_path} {local_path}', shell=True)
    subprocess.run(f'adb -s {device_name} shell rm {remote_path}', shell=True)
    print("pcap 文件保存至: ", local_path)
    return local_path, path

def save_round_log(round_log, log_dir, json_filename, iteration, ts):
    """
    保存本轮操作日志到 txt 文件中。日志内容为每个操作的类型、录制时的时间戳及变异信息。
    文件名格式: {json_filename}_iter_{iteration+1}.txt
    """
    # txt_filename = os.path.join(log_dir, f"{json_filename}_iter_{iteration+1}.txt")
    txt_filename = os.path.join(log_dir, f"{json_filename}_{ts}.txt")
    with open(txt_filename, "w", encoding="utf-8") as f:
        for line in round_log:
            f.write(line + "\n")
    print("操作日志保存至：", txt_filename)

def playback(json_filename):
    global pages, page_index, operations, operations_index, page_list, index_list, last_input_op_index
    global mutation_enabled, mutation_error_counts
    pages = {}
    operations = {}
    page_index = 0
    operations_index = 0
    page_list = []
    index_list = []
    last_input_op_index = None
    mutation_enabled = {}       # 每次回放重置
    mutation_error_counts = {}
    if 'user3' in json_filename:
        epoch = test_epoch
        global_mutation_enabled = 0
    else:
        epoch = train_epoch
        global_mutation_enabled = 1
        

    return experiment_wig.playback(globals(), json_filename, epoch, global_mutation_enabled)


    if not recorded_operations:
        print("录制数据中没有操作记录")
        return
    print("开始回放，共 %d 个操作" % len(recorded_operations))
    base_time = recorded_operations[0].get("timestamp", 0)
    
    iteration = 0

    while True:
        print(f"回放 {iteration + 1} / {epoch}")
        # 启动 tcpdump
        is_error = False  # 如果出错直接不执行动作
        plus_one = 0
        close_and_restart_app(app_name)
        time.sleep(12)  # 等待应用启动
        tcpdump_proc, remote_pcap, ts = start_tcpdump(iteration+1, json_filename)
        time.sleep(2)
        round_log = []
        for i, op in enumerate(recorded_operations):
            
            if is_error == True:
                break

            if i not in mutation_enabled:
                # mutation_enabled[i] = True
                mutation_enabled[i] = {"enabled": True, "operation_type": op.get("operation_type")}
                mutation_error_counts[i] = 0
            if mutation_error_counts[i] >= 2:
                mutation_enabled[i]["enabled"] = False
            
            is_mutation = op.get("mutation")
            if is_mutation == 0:
                mutation_enabled[i]["enabled"] = False
                print("****固定该动作不变异****")
            

            
            if i == 0:
                wait_time = op.get("timestamp", 0) - base_time
            else:
                wait_time = op.get("timestamp", 0) - recorded_operations[i-1].get("timestamp", 0)
            if wait_time > 0:
                print("记录中，等待 %.2f 秒后执行操作 #%d" % (wait_time, i))
                if global_mutation_enabled == 0:
                    print("------------no mutation---------")
                    time.sleep(wait_time)
                else:
                    random_sleep = wait_time * random.uniform(0.7, 1.3)
                    print("随机后等待" + str(random_sleep) + "秒")
                    time.sleep(random_sleep)
    
            op_type = op.get("operation_type")
            
            # log_line = f"operation_index #{i}: operation_type {op_type}, current_time: {time.time():.3f}, Xpath: {}"
            # round_log.append(log_line)
            
            if op_type == "click":
                rec_widget_key = op.get("widget_key")
                ui_list, current_page_key, package_set = get_app_info.get_views(d, app_name, y_pixel_num, -1)
  

                # 先用现有的 v2 查找控件
                found = find_widget_in_page_v2(rec_widget_key, ui_list)
                click_pos = op.get("click_position")
                if not found and not click_pos:
                    print("暂未找到控件，向下翻页，再次寻找")
                    screen_center_x = x_pixel_num / 2
                    screen_center_y = y_pixel_num / 2
                    swipe_distance = 0.2 * x_pixel_num
                    
                    start = (screen_center_x, screen_center_y + swipe_distance)
                    end = (screen_center_x, screen_center_y - swipe_distance)
                    d.swipe(start[0], start[1], end[0], end[1], duration=0.5) 
                    d.swipe(start[0], start[1], end[0], end[1], duration=0.5) 
                    d.swipe(start[0], start[1], end[0], end[1], duration=0.5) 
                    found = find_widget_in_page_v2(rec_widget_key, ui_list)
                
                if found:
                    widget_key, widget_bound = found
                    x1, x2, y1, y2 = widget_bound
                    click_x = (x1 + x2) / 2
                    click_y = (y1 + y2) / 2 
                    if mutation_enabled[i]['enabled'] == False or global_mutation_enabled == 0: 
                        print("------------no mutation---------")
                        print("操作 #%d：点击匹配到控件中心位置 (%.1f, %.1f)" % (i, click_x, click_y))
                        d.click(click_x, click_y)
                        rec_widget_key = op.get("widget_key")
                        found_xpath = rec_widget_key[4]   # 先把录制的 XPath 存到 found_xpath，保证后续可用
                        ui_list, _, _ = get_app_info.get_views(d, app_name, y_pixel_num, -1)
                        found = find_widget_in_page_v2(rec_widget_key, ui_list)
                    
                    else:
                        found_xpath = widget_key[4]
                        # print("XPATH!!!", found_xpath)

                        # -------- 新增：尝试做相似控件变异 -----------
                        # 1) 获取页面层级 XML -> UIElement list
                        xml_dump = d.dump_hierarchy()
                        root = ET.fromstring(xml_dump)
                        ui_tree = similar_controls.build_element_tree(root)
                        all_elems = similar_controls.flatten_ui_tree(ui_tree)
                        
                        # 2) 分组
                        groups = similar_controls.group_similar_elements(all_elems)                    
                        
                        # 3) 找到 found 对应的 UIElement（需要匹配 bound 或 resourceId 来识别？）
                        #    由于 find_widget_in_page_v2 返回的只是 (widget_key, widget_bound) 纯元组，
                        #    我们需要在 all_elems 中找到同样 bound 的那个 UIElement。
                        candidate_elem = None
                        for e in all_elems:
                            xp_e = similar_controls.generate_xpath_lite(e)
                            if xp_e == found_xpath:
                                # print("########", xp_e)
                                candidate_elem = e
                                break
                        
                        # 4) 如果在 group 里能找到 candidate_elem，就随机取一个做变异点击
                        if candidate_elem: 
                        
                            same_group = similar_controls.find_similar_in_groups(candidate_elem, groups)
                            # print("!!!!!!!!!!!!!!!!", same_group)
                            if same_group and len(same_group) > 1:
                                # 随机挑选同组内任意元素
                                mutated_elem = random.choice(same_group)
                                # 解析这个 mutated_elem 的 bound
                                b2 = similar_controls.get_bounds(mutated_elem)
                                # Xpath
                                found_xpath = similar_controls.generate_xpath_lite(mutated_elem)
                                if b2:
                                    left2, top2, right2, bottom2 = b2
                                    click_x = (left2 + right2) / 2
                                    click_y = (top2 + bottom2) / 2
                                    print(f"【变异点击】操作 #{i}: 在相似控件上点击 ({click_x:.1f}, {click_y:.1f})")

                        # 5) 点击
                        print("操作 #%d：点击最终控件位置 (%.1f, %.1f)" % (i, click_x, click_y))
                        d.click(click_x, click_y)

                    log_line = f"operation_index:#{i}: operation_type:{op_type}, current_time:{time.time():.3f}, Xpath:{found_xpath}"
                    round_log.append(log_line)
                    with open('click.txt', 'a') as f:
                        f.write(f"{json_filename}, {device_name}, 1")
                else:
                    click_pos = op.get("click_position")
                    if click_pos:
                        print("操作 #%d：未匹配到控件，使用录制的点击坐标" % i)
                        abs_x = click_pos[0] * x_pixel_num
                        abs_y = click_pos[1] * x_pixel_num
                        if abs_y < y_pixel_num * 0.9:
                            print("操作 #%d：点击坐标 (%.1f, %.1f)" % (i, abs_x, abs_y))
                            d.click(abs_x, abs_y)

                            log_line = f"operation_index:#{i}: operation_type:{op_type}, current_time:{time.time():.3f}, click_point_x:{abs_x}, click_point_y:{abs_y}"
                            round_log.append(log_line)
                        else:
                            screen_center_x = x_pixel_num / 2
                            screen_center_y = y_pixel_num / 2
                            swipe_distance = 0.2 * x_pixel_num
                    
                            start = (screen_center_x, screen_center_y + swipe_distance)
                            end = (screen_center_x, screen_center_y - swipe_distance)
                            d.swipe(start[0], start[1], end[0], end[1], duration=0.5) 
                            abs_y = abs_y - 2 * swipe_distance
                            d.click(abs_x, abs_y)

                    else:
                        print("error!!!!!!!!!!!!!!")
                        # if i > 0:
                        #     mutation_error_counts[i-1] += 1
                        prev_click_index = None
                        for j in range(i-1, -1, -1):
                            # print("???????????", recorded_operations[j])
                            if recorded_operations[j].get("operation_type") == "click":
                                prev_click_index = j
                                print("???????????????????????", prev_click_index)
                                break
                        if prev_click_index is not None and plus_one == 0:
                            mutation_error_counts[prev_click_index] += 1
                        plus_one = 1
                        is_error = True
                        with open('click.txt', 'a') as f:
                            f.write(f"{json_filename}, {device_name}, 0")
                        with open("error.log", "a", encoding="utf-8") as log_file:
                            log_file.write(f"回放轮次: {iteration+1}, 文件: {json_filename} —— 点击操作 #{i} 未匹配到控件且无录制点击坐标\n")
                        continue
                    
            elif op_type == "input":
                # candidate = spark_api.ask_ai(f"Please provide a similar word based on the input word：{op.get('input_text', '')}")
                # candidate = spark_api.ask_ai(f"给我“{op.get('input_text', '')}“的一个相同语种的同类词，输出只给我这个词，不需要翻译和双引号") 
                if mutation_enabled[i]['enabled'] == False or global_mutation_enabled == 0: 
                    print("------------no mutation---------")
                    input_text = op.get('input_text', '')
                elif is_input_list == 1:
                    input_text = random.choice(input_lines)
                else:
                    candidate = spark_api.ask_ai(f"Provide a single word in the same category as “{op.get('input_text', '')}”. Reply with the word only.")   
                    input_text = candidate.strip()
                print("########input:", input_text)
                rec_widget_key = op.get("widget_key")
                ui_list, current_page_key, package_set = get_app_info.get_views(d, app_name, y_pixel_num, -1)
                
                found = find_widget_in_page_v2(rec_widget_key, ui_list)
                if found is None:
                    found = find_input_widget(ui_list)
                if found:
                    widget_key, widget_bound = found
                    resource_id = widget_key[1]
                    if resource_id:
                        # element = d.xpath("")
                        # element = d(resourceId=resource_id)
                        element = d(className="android.widget.EditText")

                        # 检查控件是否存在
                        if element.exists:
                            print("控件存在！！！！！！！！")
                        else:
                            print("控件不存在！！！！！！")
                        
                        print(f"操作 #{i}：在输入框中粘贴文本: {input_text}")
                        # element.click()
                        # time.sleep(0.2)
                        # element.clear_text()
                        # time.sleep(0.2)
                        element.set_text(input_text)
                        # print(element)
                        # element.send_keys(input_text)
                        d.set_fastinput_ime(False)
                    else:
                        # x1, x2, y1, y2 = widget_bound
                        # click_x = (x1 + x2) / 2
                        # click_y = (y1 + y2) / 2
                        print(f"操作 #{i}：输入框没有resourceID 后粘贴文本: {input_text}")
                        if found[0][5] != True:
                            x1, x2, y1, y2 = widget_bound
                            click_x = (x1 + x2) / 2
                            click_y = (y1 + y2) / 2
                            d.click(click_x, click_y)
                            print("点击输入框")
                        d.send_keys(input_text)
                        time.sleep(0.5)
                        d.set_fastinput_ime(False)
                    log_line = f"operation_index:#{i}: operation_type:{op_type}, current_time:{time.time():.3f}, Xpath:{found_xpath}, input_text:{input_text}"
                    round_log.append(log_line)
                    with open('input.txt', 'a') as f:
                        f.write(f"{json_filename}, {device_name}, 1")
                else:
                    with open('input.txt', 'a') as f:
                        f.write(f"{json_filename}, {device_name}, 0")
                    print("***********")
                    is_error = True
                    # if i > 0:
                    #     mutation_error_counts[i-1] += 1
                    prev_click_index = None
                    for j in range(i-1, -1, -1):
                        if recorded_operations[j].get("operation_type") == "click":
                            prev_click_index = j
                            break
                    if prev_click_index is not None:
                        mutation_error_counts[prev_click_index] += 1
                    plus_one = 1
                    with open("error.log", "a", encoding="utf-8") as log_file:
                        log_file.write(f"回放轮次: {iteration+1}, 文件: {json_filename} —— 输入操作匹配不上控件\n")
                    continue
                
            elif op_type == "search":
                rec_widget_key = op.get("widget_key")
                ui_list, current_page_key, package_set = get_app_info.get_views(d, app_name, y_pixel_num, -1)
                if rec_widget_key[0] == "com.google.android.inputmethod.latin":
                    click_x = search_bound_table["com.google.android.inputmethod.latin"][0] * x_pixel_num
                    click_y = y_pixel_num - search_bound_table["com.google.android.inputmethod.latin"][1] * x_pixel_num
                    print("操作 #%d：执行搜索操作，点击搜索控件 (%.1f, %.1f)" % (i, click_x, click_y))
                    d.click(click_x, click_y)
                    log_line = f"operation_index:#{i}: operation_type:{op_type}, current_time:{time.time():.3f}"
                    round_log.append(log_line)
                    with open('search.txt', 'a') as f:
                        f.write(f"{json_filename}, {device_name}, 1")
                
                
                else:
                    print("SEARCH ERROR!!!!")
                    with open('search.txt', 'a') as f:
                        f.write(f"{json_filename}, {device_name}, 0")
                    plus_one = 1
                    with open("error.log", "a", encoding="utf-8") as log_file:
                        log_file.write(f"回放轮次: {iteration+1}, 文件: {json_filename} —— 搜索操作找不到搜索控件\n")
                    continue
                    
            elif op_type in ["swipe_up", "swipe_down", "swipe_left", "swipe_right"]:
                with open('swipe.txt', 'a') as f:
                        f.write(f"{json_filename}, {device_name}, 1")
                if "start_point" in op and "end_point" in op:
                    sp = op["start_point"]
                    ep = op["end_point"]
                    abs_start = (sp[0] * x_pixel_num, sp[1] * y_pixel_num)
                    abs_end = (ep[0] * x_pixel_num, ep[1] * y_pixel_num)
                    if global_mutation_enabled == 0 or mutation_enabled[i]["enabled"] == False:
                        print("------------no mutation---------")
                        random_num = 1
                    else:
                        random_num = random.randint(1, 3)
                    for i in range(random_num):
                        print("操作 #%d：执行滑动 %s 从 %s 到 %s" % (i, op_type, abs_start, abs_end))
                        d.swipe(abs_start[0], abs_start[1], abs_end[0], abs_end[1], duration=0.5)
                    
                    log_line = f"operation_index:#{i}: operation_type:{op_type}, current_time:{time.time():.3f}, start_point:{sp}, end_point:{ep}"
                    round_log.append(log_line)
                else:
                    screen_center_x = x_pixel_num / 2
                    screen_center_y = y_pixel_num / 2
                    swipe_distance = 0.2 * x_pixel_num
                    if op_type == "swipe_up":
                        start = (screen_center_x, screen_center_y + swipe_distance)
                        end = (screen_center_x, screen_center_y - swipe_distance)
                    elif op_type == "swipe_down":
                        start = (screen_center_x, screen_center_y - swipe_distance)
                        end = (screen_center_x, screen_center_y + swipe_distance)
                    elif op_type == "swipe_left":
                        start = (screen_center_x + swipe_distance, screen_center_y)
                        end = (screen_center_x - swipe_distance, screen_center_y)
                    elif op_type == "swipe_right":
                        start = (screen_center_x - swipe_distance, screen_center_y)
                        end = (screen_center_x + swipe_distance, screen_center_y)
                    print("操作 #%d：执行滑动 %s 从 %s 到 %s" % (i, op_type, start, end))
                    d.swipe(start[0], start[1], end[0], end[1], duration=0.5)   
            else:
                print(f"操作 #{i}：未知操作类型 {op_type}，跳过")

        time.sleep(12)
        if is_error == False:
            stop_tcpdump(tcpdump_proc, remote_pcap)
            if 'user3' in json_filename:
                log_dir = "./data_plus/test_data/txt_data/" + device_name + "/" + app_name + "/" + json_filename
            else:
                log_dir = "./data_plus/train_data/txt_data/" + device_name + "/" + app_name + "/" + json_filename

            if not os.path.exists(log_dir):
                os.makedirs(log_dir)
            save_round_log(round_log, log_dir, json_filename, iteration, ts)
        if plus_one == 0:
            iteration += 1
        if iteration >= epoch:
            break
        print("++++++++++++++++", mutation_enabled)
        print("----------------", mutation_error_counts)
    print("回放完成！")

if __name__ == '__main__':
    json_files = glob.glob("./recorded_path/*.json")
    for json_file in json_files:
        print("处理录制文件:", json_file)
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
      
        data = experiment_wig.prepare_recording(data)
        recorded_pages = [data["page"][k] for k in sorted(data["page"], key=lambda x: int(x))]
        recorded_operations = [data["operations"][k] for k in sorted(data["operations"], key=lambda x: int(x))]
        input_candidates = {}
        json_filename = os.path.splitext(os.path.basename(json_file))[0]
        playback(json_filename)
