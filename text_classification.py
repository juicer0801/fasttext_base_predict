"""
案例:
    演示 Fasttext实现 文本分类案例.

文本分类的几种场景:
    二分类问题:
    单标签多分类:
    多标签多分类:  一般会拆解成 多个 二分类问题解决.

例如: 数据格式如下, 如何处理呢?
            标签                                                      特征
    __label__soup __label__texture __label__standards       What is the correct consistency of a cream soup?

思路:
    转成 多个 二分类问题即可, 例如:

                    特征                                                标签
        What is the correct consistency of a cream soup?            __label__soup
        What is the correct consistency of a cream soup?            __label__texture
        What is the correct consistency of a cream soup?            __label__standards


细节:
    1. Fasttext确实训练和预测较快, 但是精度相对不是特别高, 我们可以优化下.
    2. 优化思路为(参考):
        1. 对数据做预处理, 统一小写, 单词和符号分离...
        2. 修改训练轮数.
        3. 调整学习率.
        4. 增加N-Gram
        5. 调整损失函数.
        6. 自动调参.
        7. 生产环境中, 可能会涉及到 多分类多标签的问题, 一般会拆解成: 多个二分类来解决.
        8. 保存和加载模型.

"""

import fasttext
from functools import lru_cache

import re
import unicodedata

# 全局配置
TRAIN_PATH = "./data/cooking_train.txt"    # 训练集
VALID_PATH = "./data/cooking_valid.txt"    # 测试集
MODEL_PATH = "./model/model.bin"           # 模型保存路径

# 数据预处理
@lru_cache(maxsize=2048)
def normalize_text(s: str) -> str:
    """NFD 去音调 → casefold → 保留字母与 .!? → 压缩空白。

    lru_cache 的理由：输入是 str（可哈希）、输出是 str、纯函数（无副作用），
    且 interactive_translate 用户反复输入同一句时命中率明显。
    maxsize 而非 @cache：给内存封顶，防止任意用户输入无限膨胀。
    """
    s = unicodedata.normalize("NFD", s)                          # 拆解变音符号
    s = "".join(c for c in s if not unicodedata.category(c).startswith("Mn"))
    s = s.casefold().strip()                                     # 统一小写
    s = re.sub(r"([.!?])", r" \1", s)                            # 标点前插空格
    s = "".join(c if c.isalpha() or c.isspace() or c in ".!?" else " " for c in s)
    return " ".join(s.split())                                   # 合并连续空白

# 测试数据预处理
def test_normalize_text():
    text = "What is the correct consistency of a cream soup ?"
    print(f'原始数据为: {text}')
    print(f'处理后的数据为: {normalize_text(text)}')

# 训练fasttext模型
def train_fasttext():

    # 1. 获取训练模型(有监督训练: 有特征, 有标签) -> 得到训练好的模型.
    model = fasttext.train_supervised(TRAIN_PATH, epoch=30, lr=0.1, wordNgrams=2, loss='hs')

    # 2. 使用模型进行预测.
    # 预测第1条样本.
    result1 = model.predict('How is mass egg-frying performed?')
    print(f'result1的预测结果为: {result1}')

    # 预测第2条样本
    result2 = model.predict('Using liquid nitrogen for tenderizing octopus?')
    print(f'result2的预测结果为: {result2}')

    # 3. 测试模型(看看日志)
    result3 = model.test(VALID_PATH)
    print(f'模型在测试集上的测试结果: {result3}')       # [验证集样本数量, 精度(准确率), 召回率]


# 自动调参
def auto_tune_fasttext():
    # 手动调节和寻找超参数是非常困难的, 因为参数之间可能相关, 并且不同数据集需要的超参数也不同,
    # 因此可以使用fasttext的autotuneValidationFile参数进行自动超参数调优.
    # autotuneValidationFile参数需要指定验证数据集所在路径, 它将在验证集上使用随机搜索方法寻找可能最优的超参数.
    # 使用autotuneDuration参数可以控制随机搜索的时间, 默认是300s, 根据不同的需求, 我们可以延长或缩短时间.
    # 验证集路径'cooking.valid', 随机搜索600秒
    model = fasttext.train_supervised(input=TRAIN_PATH,
                                           autotuneValidationFile=VALID_PATH,
                                           autotuneDuration=600)

    # 2. 使用模型进行预测.
    # 预测第1条样本.
    result1 = model.predict('How is mass egg-frying performed?')
    print(f'result1的预测结果为: {result1}')

    # 预测第2条样本
    result2 = model.predict('Using liquid nitrogen for tenderizing octopus?')
    print(f'result2的预测结果为: {result2}')

    # 3. 测试模型(看看日志)
    result3 = model.test(VALID_PATH)
    print(f'模型在测试集上的测试结果: {result3}')       # [验证集样本数量, 精度(准确率), 召回率]


# 多标签多分类
def multi_label_classification():
    model = fasttext.train_supervised(input=TRAIN_PATH, epoch=30, lr=0.1, wordNgrams=2, loss='ova')
    model.predict('What is the correct consistency of a cream soup ?', k=3, threshold=0.5)


# 保存和加载模型
def save_and_load_model():
    # 1. 保存模型
    model = fasttext.train_supervised(input=TRAIN_PATH, epoch=30, lr=0.1, wordNgrams=2, loss='ova')
    model.save_model(MODEL_PATH)

    # 2. 加载模型
    model = fasttext.load_model(MODEL_PATH)

    # 测试模型
    result = model.predict('What is the correct consistency of a cream soup ?', k=3, threshold=0.5)
    print(f'测试结果为: {result}')


if __name__ == '__main__':
    test_normalize_text()
    auto_tune_fasttext()
