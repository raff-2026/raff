
import collections
import datetime
import subprocess
import time
import threading
import numpy as np
import uiautomator2 as u2
from uiautomator2 import Direction
import socket
import re
import pickle
from os.path import exists
from paddleocr import PaddleOCR
from PIL import Image
import cv2
import operate_devices
import pytesseract
from PIL import Image
import spark_api
import xml.etree.ElementTree as ET

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


package_filter_set = set()
package_filter_set.add('android')

def get_path(element):
    max_step = 10
    parent_list = []
    current_element = element
    while True:
        try:
            parent_element = current_element.parent()
        except Exception as exc:
            print(exc)
            break
        if parent_element is not None and len(parent_list) < max_step:
            # 从父控件的属性中获取真实的 index 值
            parent_index = parent_element.attrib.get('index', None)
            if parent_index is None:
                break
            # 如果父控件没有文本信息，则认为到此为止
            if parent_element.text is None:
                break
            parent_element_info = parent_element.info
            parent_list.append([parent_index, parent_element_info['packageName'], 
                                parent_element_info['resourceId'], parent_element_info['className']])
            current_element = parent_element
        else:
            break
    return parent_list

def generate_xpath_lite(element):
    """
    生成一个简化版的 XPath 表达式，用以描述控件在页面中的层级位置。
    这里利用 get_path() 获取父级链，每个节点使用其真实的 index 与 class 生成描述。
    """
    parent_chain = get_path(element)
    # 逆序以从根到当前
    parent_chain = parent_chain[::-1]
    xpath_parts = []
    for p in parent_chain:
        # p: [真实index, packageName, resourceId, className]
        xpath_parts.append(f"*[@class='{p[3]}' and @index='{p[0]}']")
    # 当前元素，取其真实的 index
    current_index = element.attrib.get('index', '')
    info_table = element.info
    # current_part = f"*[@class='{info_table['className']}' and @index='{current_index}' and @resourceId='{info_table['resourceId']}']"
    current_part = f"*[@class='{info_table['className']}' and @index='{current_index}']"
    xpath_parts.append(current_part)
    xpath_lite = "/" + "/".join(xpath_parts)
    return xpath_lite


def element_key(element):
    info_table = element.info
    xpath_lite = generate_xpath_lite(element)
    key = [info_table['packageName'], info_table['resourceId'],
           info_table['className'], info_table['scrollable'], xpath_lite, info_table['focused']]
    position = element_position(element)
    return key, position


def element_position(element):
    info_table = element.info
    if info_table.__contains__('bounds'):
        bounds = info_table['bounds']
        bound_left = bounds['left']
        bound_top = bounds['top']
        bound_right = bounds['right']
        bound_bottom = bounds['bottom']
    position = [bound_left, bound_right, bound_top, bound_bottom]
    return position


def get_page_key(d,app_name):
    elements = d.xpath('//*[@clickable="true"]').all()

    if len(elements) == 0:
        return None, []
    ui_key = []
    for elem in elements:
        info_table = elem.info
        if info_table['enabled'] == 'false':
            continue
        elif info_table['clickable'] == 'false':
            continue
        elif info_table['packageName'] != app_name:
            continue
        elif len(info_table['resourceId']) == 0:
            # print("111")
            continue

        info_table = elem.info
        elem_key = [info_table['packageName'], info_table['resourceId'], info_table['className'], info_table['text']]

        ui_key.append(elem_key)
    # print(len(ui_key))
    # text = spark_api.ask_ai(str(ui_key) + "这是ui界面的信息，用20字以内概括页面功能")
    # print(text)
    return ui_key

# 通过图片识别得到输入文本
def get_input_text(d, app_name):
    elements = d.xpath('//*[@focused="true"]').all()
    if len(elements) == 1 and elements[0].info['packageName'] == app_name:
        operate_devices.get_screen_shot(d, "input", app_name)
        position = element_position(elements[0])
        operate_devices.save_input_widget_image("input", position)
        input_text = operate_devices.extract_text(r'img_specific/input_widget.jpg')
        return  input_text


def get_input_text_v2(d):
    """
    利用 uiautomator2 的 dump_hierarchy() 方法获取当前界面的 XML，
    然后解析 XML，查找属性 focused="true" 的节点，返回其 text 属性内容。
    如果未找到或出错，则返回空字符串。
    """
    
    try:
        xml = d.dump_hierarchy()
        root = ET.fromstring(xml)
        for node in root.iter():
            # 有些控件的属性可能写成 "focused" : "true"
            if node.attrib.get("focused") == "true" and node.attrib.get("class") == "android.widget.EditText":
                text = node.attrib.get("text", "")
                return text
            elif node.attrib.get("focused") == "true":
                text = node.attrib.get("text", "")
                return text
        return ""
    except Exception as e:
        print("get_input_text_v2 出现异常：", e)
        return ""

def get_views(d, app_name,y_pixel_num, index):
    if globals().get('wig_recorded_pages_only', False):
        index = -1
    if index != -1:
        operate_devices.get_screen_shot(d, index, app_name)
    elements = d.xpath('//*[@clickable="true"]').all()
    if len(elements) == 0:
        return [], [], ()
    ui_list = []
    page_list = []
    package_set = set()
    screen_baseline = 0
    screen_bottom = y_pixel_num


    for elem in elements:
        if not elem.info.get('clickable', False) and not elem.info.get('scrollable', False) and not elem.info.get('enabled', False):
            continue  # 跳过不可交互的控件
        package_name = elem.info['packageName']
        package_set.add(package_name)

        
        if elem.info['resourceId'] == 'com.android.systemui:id/home':
            screen_bottom = elem.info['bounds']['top']

        if package_name != 'com.android.systemui':
            widget_top = elem.info['bounds']['top']
            widget_bottom = elem.info['bounds']['bottom']
            if widget_top < screen_bottom:
                screen_bottom = widget_top
            if widget_bottom > screen_baseline:
                screen_baseline = widget_bottom


        if package_name == 'com.android.systemui':
            continue

        # print("screen_baseline", screen_baseline)
        # print("screen_bottom", screen_bottom)
        # print("package_set", package_set)

        elem_key, elem_position = element_key(elem)
        ui_list.append([elem_key, elem_position])


    package_set = list(package_set)
    page_list = get_page_key(d, app_name)



    return ui_list, page_list, package_set



def merge_nested_controls(ui_list):
    print("PRE", len(ui_list))
    merge_ui_list = []
    for i, ui_i in enumerate(ui_list):
        # i 是用来筛选最大非平行嵌套的控件
        bound_i = ui_i[1]

        for j, ui_j in enumerate(ui_list):
            if j == i:
                continue

            # 查找有无 j 嵌套 i
            bound_j = ui_j[1]

            if not (bound_j[0] <= bound_i[0] and bound_j[1] >= bound_i[1] and
                    bound_j[2] <= bound_i[2] and bound_j[3] >= bound_i[3]):
                continue
            is_nested = set()
            is_j_father = True
            for k, ui_k in enumerate(ui_list):
                if k == i or k == j:
                    continue
                # 查找有无 k 与 i 平行嵌套与 j
                bound_k = ui_k[1]

                if not (bound_j[0] <= bound_k[0] and bound_j[1] >= bound_k[1] and
                bound_j[2] <= bound_k[2] and bound_j[3] >= bound_k[3]):
                    continue

                # k 嵌套于 j 并且 k 与 i 不相交
                if (bound_k[0] >= bound_i[1] or bound_k[1] <= bound_i[0] or
                bound_k[2] >= bound_i[3] or bound_k[3] <= bound_i[2]):
                    is_j_father = False
                # j 嵌套于 k
                elif (bound_k[0] <= bound_j[0] and bound_k[1] >= bound_j[1] and
                    bound_k[2] <= bound_j[2] and bound_k[3] >= bound_j[3]):
                    is_j_father = False



        is_nested.add(is_j_father)
        if True not in is_nested:
            merge_ui_list.append(ui_i)
    print("YES!!!", len(merge_ui_list))
    return  merge_ui_list






