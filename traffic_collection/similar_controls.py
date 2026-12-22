import re
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

# ======== 自定义 UIElement 类，用于包装每个节点并记录父节点 ========
class UIElement:
    def __init__(self, element, parent=None):
        self.element = element      # ElementTree 节点
        self.parent = parent        # 父级 UIElement 对象
        self.children = []
    
    @property
    def attrib(self):
        return self.element.attrib

    @property
    def info(self):
        # 构造一个 info 字典，包含常用属性
        return {
            "className": self.element.attrib.get("class", ""),
            "resourceId": self.element.attrib.get("resource-id", ""),
            "packageName": self.element.attrib.get("package", "")
        }
    
    @property
    def bound(self):
        # bounds 格式一般为 "[left,top][right,bottom]"
        return self.element.attrib.get("bounds", "")
    
    @property
    def text(self):
        return self.element.attrib.get("text", "")
    
    def get_parent(self):
        return self.parent
    

# ======== 遍历 XML，构造 UIElement 树 ========
def build_element_tree(et_element, parent_ui=None):
    ui_element = UIElement(et_element, parent_ui)
    for child in et_element:
        child_ui = build_element_tree(child, ui_element)
        ui_element.children.append(child_ui)
    return ui_element

def flatten_ui_tree(ui_element):
    """递归将 UIElement 树扁平化为列表"""
    elements = [ui_element]
    for child in ui_element.children:
        elements.extend(flatten_ui_tree(child))
    return elements

# ======== 生成控件路径相关函数 ========
def get_path(element, max_step=10):
    """
    从当前元素向上获取父级链，每一项为：[真实index, packageName, resourceId, className]
    注意：这里以属性 'index' 作为真实 index，若不存在则中断。
    """
    parent_list = []
    current_element = element
    steps = 0
    while current_element.parent is not None and steps < max_step:
        parent_element = current_element.get_parent()
        if parent_element is None:
            break
        parent_index = parent_element.attrib.get('index', None)
        if parent_index is None:
            break
        # 如果父控件没有文本信息，则认为到此为止（可根据实际需求调整）
        if parent_element.text is None:
            break
        parent_info = parent_element.info
        parent_list.append([
            parent_index, 
            parent_info['packageName'], 
            parent_info['resourceId'], 
            parent_info['className']])
        current_element = parent_element
        steps += 1
    return parent_list

def generate_xpath_lite(element):
    """
    生成一个简化版的 XPath 表达式，用以描述控件在页面中的层级位置，
    利用 get_path() 获取父级链，每个节点使用其真实的 index 与 class 生成描述。
    """
    parent_chain = get_path(element)
    parent_chain = parent_chain[::-1]  # 从根到当前
    xpath_parts = []
    for p in parent_chain:
        # 每一项格式：*[@class='...' and @index='...']
        xpath_parts.append(f"*[@class='{p[3]}' and @index='{p[0]}']")
    current_index = element.attrib.get('index', '')
    info_table = element.info
    # current_part = f"*[@class='{info_table['className']}' and @index='{current_index}' and @resourceId='{info_table['resourceId']}']"
    current_part = f"*[@class='{info_table['className']}' and @index='{current_index}']"
    xpath_parts.append(current_part)
    xpath_lite = "/" + "/".join(xpath_parts)
    # print(xpath_lite)
    return xpath_lite

# ======== 位置与 scrollable ========
def get_bounds(element):
    """
    解析控件 bound 字符串，返回 [left, top, right, bottom] 的整数列表
    """
    nums = list(map(int, re.findall(r'\d+', element.bound)))
    return nums if len(nums) == 4 else None

def is_aligned(e1, e2, tol=5):
    """
    判断两个控件的 bounds 是否在同一行或同一列对齐，
    即：左右边界或上下边界相等（允许有 tol 像素的误差）。
    """
    b1 = get_bounds(e1)
    b2 = get_bounds(e2)
    if not b1 or not b2:
        return False
    left1, top1, right1, bottom1 = b1
    left2, top2, right2, bottom2 = b2
    # 判断是否在同一行：上下边界相似
    same_row = abs(top1 - top2) <= tol and abs(bottom1 - bottom2) <= tol
    # 判断是否在同一列：左右边界相似
    same_col = abs(left1 - left2) <= tol and abs(right1 - right2) <= tol
    return same_row or same_col

def has_scrollable_ancestor(e):
    """
    向上查找父节点，若发现某个祖先节点的属性 scrollable="true" 则返回 True
    """
    current = e
    while current:
        scrollable_attr = current.attrib.get("scrollable", "")
        if scrollable_attr == "true":
            return True
        current = current.parent
    return False

def is_clickable(e):
    """
    判断控件自身是否可点击
    """
    clickable_attr = e.attrib.get("clickable", "")
    return clickable_attr.lower() == "true"

def is_enabled(e):
    enabled_attr = e.attrib.get("enabled","")
    return enabled_attr.lower() == "true"

# ======== 相似控件分组 ========
ALLOWED_CLASSES = {
    "android.widget.LinearLayout",
    "android.widget.RelativeLayout",
    "android.widget.FrameLayout",
    "android.view.ViewGroup",
    "android.view.View"
}

def is_similar_xpath(xpath1, xpath2):
    """
    判断两个 xpath 是否只有一个 index 值不同，
    且其它部分（class, resourceId）完全相同。
    """
    parts1 = [p for p in xpath1.split("/") if p]
    parts2 = [p for p in xpath2.split("/") if p]
    if len(parts1) != len(parts2):
        return False
    diff_count = 0
    pattern = re.compile(r"@class='([^']+)' and @index='([^']+)'(?: and @resourceId='([^']+)')?")
    for p1, p2 in zip(parts1, parts2):
        m1 = pattern.search(p1)
        m2 = pattern.search(p2)
        if m1 and m2:
            class1, index1, res1 = m1.groups()
            class2, index2, res2 = m2.groups()
            if class1 != class2 or res1 != res2:
                return False
            if index1 != index2:
                diff_count += 1
        else:
            if p1 != p2:
                return False
    return diff_count == 1

def group_similar_elements(elements):
    """
    遍历所有控件，将符合条件：
      - 属于允许类型
      - xpath 只差一个 index
     
      - 均有 scrollable="true" 的祖先控件
    的控件归为一组
    """
    groups = []
    used = set()
    for i, e1 in enumerate(elements):
        # 先判断 e1 是否在允许的类，且有 scrollable 祖先
        # if e1.info['className'] not in ALLOWED_CLASSES:
        #     continue
        if not has_scrollable_ancestor(e1):
            continue
        if not is_clickable(e1) and not is_enabled(e1):
            continue
        
        if i in used:
            continue
        group = [e1]
        xpath1 = generate_xpath_lite(e1)
        
        for j, e2 in enumerate(elements[i+1:], start=i+1):
            # 同样判断 e2 是否在允许的类，并且有 scrollable 祖先
            # if e2.info['className'] not in ALLOWED_CLASSES:
            #     continue
            if not is_clickable(e2) and not is_enabled(e2):
                continue
            if not has_scrollable_ancestor(e2):
                continue
            if j in used:
                continue
            
            xpath2 = generate_xpath_lite(e2)
            
            # 并且两者都拥有 scrollable="true" 祖先
            # if is_similar_xpath(xpath1, xpath2) and is_aligned(e1, e2):
            if is_similar_xpath(xpath1, xpath2):
                group.append(e2)
                used.add(j)
        
        if len(group) > 1:
            groups.append(group)
    
    return groups


def find_similar_in_groups(target_elem, groups):
    """
    给定一个目标 elem，查看它在哪个 group 里，如果找到了，则返回该 group。
    否则返回 None。
    """
    for g in groups:
        if target_elem in g:
            return g
    return None
