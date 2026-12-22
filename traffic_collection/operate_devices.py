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
import pytesseract
from PIL import Image
import os
from PIL import Image, ImageDraw

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def connect_device(device_name):
    strs = device_name.split(':')
    wifi_mode = False
    # 以防有IP格式的设备名称
    try:
        socket.inet_aton(strs[0])
        wifi_mode = True
    except socket.error:
        pass
    if wifi_mode is False:
        return 0
    cmd = 'adb connect ' + device_name
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        cmd_output, error = proc.communicate()
        cmd_output = cmd_output.decode()
        print('"%s" done!' % cmd, flush=True)
        print(cmd_output, flush=True)
    except subprocess.CalledProcessError as error:
        print(error, flush=True)
    except subprocess.TimeoutExpired as exc:
        print(exc, flush=True)
        return -1
    return 0

def get_device_parameter(device_name):
    global x_pixel_num, y_pixel_num, x_max, y_max
    cmd = 'adb -s ' + device_name+' shell "wm size"'
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        cmd_output, error = proc.communicate()
        cmd_output = cmd_output.decode()
        print('"%s" done!' % cmd, flush=True)
    except subprocess.CalledProcessError as error:
        print(error, flush=True)
    except subprocess.TimeoutExpired as exc:
        print(exc, flush=True)
        return -1
    cmd_output = cmd_output.strip().replace('Physical size: ','')
    strs = cmd_output.split('x')
    x_pixel_num = int(strs[0])
    y_pixel_num = int(strs[1])
    # 分辨率
    print("x_pixel_num:", x_pixel_num, " y_pixel_num:", y_pixel_num)
    cmd = 'adb -s ' + device_name + ' shell "getevent -p"'
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        cmd_output, error = proc.communicate()
        cmd_output = cmd_output.decode()
        print('"%s" done!' % cmd, flush=True)
    except subprocess.CalledProcessError as error:
        print(error, flush=True)
    except subprocess.TimeoutExpired as exc:
        print(exc, flush=True)
        return -1
    contents = cmd_output.split('\n')
    for line in contents:
        if line.__contains__('0035'):
            pattern = re.compile('max(.+), fuzz')
            strs = re.findall(pattern, line)
            if len(strs) == 1:
                x_max = int(strs[0])
        elif line.__contains__('0036'):
            pattern = re.compile('max(.+), fuzz')
            strs = re.findall(pattern, line)
            if len(strs) == 1:
                y_max = int(strs[0])
    # 最大的屏幕可点击值
    print("X:", x_max, "Y:", y_max)
    # return x_pixel_num, y_pixel_num

    return x_pixel_num, y_pixel_num, x_max, y_max



def get_screen_shot(d, img_name, app_name):
    img_name = str(img_name)
    path = './img/' + app_name + '/' 
    if not os.path.exists(path):
        os.makedirs(path)
    d.screenshot(path + img_name+ '.jpg', format="raw")

def save_widget_image(img_name, position, app_name, index):
    original_folder = './img/' + app_name + '/'
    folder = './' + app_name + '/img_specific/'
    original_img = Image.open(original_folder + img_name + '.jpg')
    bound_left, bound_right, bound_top, bound_bottom = position
    cropped_img = original_img.crop((bound_left, bound_top, bound_right, bound_bottom))
    cropped_img.save(os.path.join(folder, img_name + '.jpg'))

def save_widget_image_v2(img_name, position, app_name, index):
    original_folder = './img/' + app_name + '/'
    folder = './img_specific/' + app_name + '/' + str(index) + '/'
    # 打开原图
    original_img = Image.open(os.path.join(original_folder, img_name + '.jpg'))
    draw = ImageDraw.Draw(original_img)
    # position 顺序为 (bound_left, bound_right, bound_top, bound_bottom)
    bound_left, bound_right, bound_top, bound_bottom = position
    # 绘制矩形框，颜色和线宽可根据需要调整
    draw.rectangle((bound_left, bound_top, bound_right, bound_bottom), outline="red", width=2)
    # 确保保存文件夹存在
    os.makedirs(folder, exist_ok=True)
    original_img.save(os.path.join(folder, img_name + '.jpg'))

def save_input_widget_image(img_name, position, app_name):
    original_folder = './' + app_name + '/img/'
    folder = './' + app_name + '/img_specific/'
    original_img = Image.open(original_folder + img_name + '.jpg')
    bound_left, bound_right, bound_top, bound_bottom = position
    cropped_img = original_img.crop((bound_left, bound_top, bound_right, bound_bottom))
    cropped_img.save(os.path.join(folder, 'input_widget.jpg'))

def extract_text_from_bounds(image_path, bounds):
    """根据控件的 bounds 对区域内图像进行 OCR 文字识别"""
    with Image.open(image_path) as img:
        cropped_img = img.crop((bounds['left'], bounds['top'], bounds['right'], bounds['bottom']))
        text = pytesseract.image_to_string(cropped_img, lang='chi_sim+eng')  # 根据需要设置语言
        # 去掉多余的空格和换行符
        clean_text = re.sub(r'\s+', '', text.strip())
    return clean_text

def extract_text(image_path):
    """根据控件的 bounds 对区域内图像进行 OCR 文字识别"""
    with Image.open(image_path) as img:
        text = pytesseract.image_to_string(img, lang='chi_sim+eng')  # 根据需要设置语言
        # 去掉多余的空格和换行符
        clean_text = re.sub(r'\s+', '', text.strip())
    return clean_text

def delete_specified_jpg_in_folder(folder_path, file_names_index):
    file_names = []
    for index in file_names_index:
        file_names.append(str(index))
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.jpg') and os.path.splitext(file)[0] in file_names:
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                    # print(f"Deleted file: {file_path}")
                except Exception as e:
                    print(f"Failed to delete {file_path}: {e}")

