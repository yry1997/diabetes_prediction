import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    特征工程类

    这个类负责所有的特征处理工作：
    1. 数值特征的标准化（消除量纲影响）
    2. 分类特征的编码（转换为模型可理解的数值）
    3. 创建新的交互特征（提高模型表达能力）
    4. 创建医学和生活方式相关的衍生特征
    """

    def __init__(self):
        """
        初始化特征工程器

        存储各种转换器（scaler、encoder等），这些转换器在训练时拟合，
        在预测时直接使用，确保数据预处理的一致性
        """
        self.scalers = {}           # 存储数值特征的标准化器
        self.encoders = {}          # 存储分类特征的编码器
        self.preprocessor = None    # 存储完整的预处理管道
        self.feature_columns = None # 存储特征列名

    def fit(self, train_df):
        """
        在训练集上拟合所有转换器

        为什么要拟合？
        - 标准化需要计算均值和方差
        - 编码器需要学习所有可能的类别
        - 这些参数在预测时必须复用，确保训练和预测的一致性

        Args:
            train_df: 训练数据DataFrame
        """
        df = train_df.copy()

        # 数值特征列表 - 这些特征的量纲不同，需要标准化
        numeric_features = ['age', 'alcohol_consumption_per_week', 'physical_activity_minutes_per_week',
                           'diet_score', 'sleep_hours_per_day', 'screen_time_hours_per_day', 'bmi',
                           'waist_to_hip_ratio', 'systolic_bp', 'diastolic_bp', 'heart_rate',
                           'cholesterol_total', 'hdl_cholesterol', 'ldl_cholesterol', 'triglycerides']

        # 分类特征列表 - 这些特征需要编码为数值
        categorical_features = ['gender', 'ethnicity', 'education_level', 'income_level',
                               'smoking_status', 'employment_status']

        # 创建数值特征预处理管道
        # 为什么要标准化？
        # 1. 消除不同特征之间的量纲差异，让模型平等对待所有特征
        # 2. 加速梯度下降等优化算法的收敛
        # 3. 符合很多算法的假设（如SVM、逻辑回归等）
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())  # 使用Z-score标准化：(x - mean) / std
        ])

        # 创建分类特征预处理管道
        # 为什么要One-Hot编码？
        # 1. 将类别转换为数值，让机器学习算法能够理解
        # 2. 避免引入不合理的顺序关系（比如LabelEncoder会把种族编码为0,1,2，会暗示顺序）
        # 3. handle_unknown='ignore'处理测试集中出现的新类别
        categorical_transformer = Pipeline(steps=[
            ('encoder', OneHotEncoder(handle_unknown='ignore'))
        ])

        # 创建列转换器，对不同的列应用不同的转换
        # 使用ColumnTransformer的好处：
        # 1. 清晰地处理不同类型的特征
        # 2. 保持代码的可维护性
        # 3. 自动拼接处理后的特征
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])

        # 在训练数据上拟合预处理器
        # 这一步会计算标准化所需的均值和方差，
        # 以及编码器所需的类别列表
        feature_cols = numeric_features + categorical_features
        self.preprocessor.fit(df[feature_cols])

        # 同时保存LabelEncoder用于可能的单独使用
        # 虽然主要使用OneHotEncoder，但有时需要LabelEncoder进行某些操作
        for col in categorical_features:
            le = LabelEncoder()
            le.fit(df[col])
            self.encoders[col] = le

        return self

    def transform(self, df):
        """
        应用特征转换

        为什么需要transform？
        - 使用fit阶段学习到的参数来转换新数据
        - 确保训练集和测试集使用相同的变换规则
        - 避免数据泄露（不使用测试集的统计信息）

        Args:
            df: 要转换的数据DataFrame

        Returns:
            转换后的DataFrame
        """
        df = df.copy()

        # 定义需要处理的特征列
        numeric_features = ['age', 'alcohol_consumption_per_week', 'physical_activity_minutes_per_week',
                           'diet_score', 'sleep_hours_per_day', 'screen_time_hours_per_day', 'bmi',
                           'waist_to_hip_ratio', 'systolic_bp', 'diastolic_bp', 'heart_rate',
                           'cholesterol_total', 'hdl_cholesterol', 'ldl_cholesterol', 'triglycerides']

        categorical_features = ['gender', 'ethnicity', 'education_level', 'income_level',
                               'smoking_status', 'employment_status']

        feature_cols = numeric_features + categorical_features

        # 使用训练好的预处理器转换数据
        if self.preprocessor:
            transformed = self.preprocessor.transform(df[feature_cols])

            # 获取OneHot编码后的特征名称
            # 这很重要，因为OneHot编码会生成多个新列
            cat_features = self.preprocessor.named_transformers_['cat']['encoder'].get_feature_names_out(categorical_features)
            feature_names = numeric_features + list(cat_features)

            # 创建新的DataFrame，保持列名清晰
            df_transformed = pd.DataFrame(transformed, columns=feature_names, index=df.index)

            return df_transformed
        else:
            # 如果预处理器不存在（独立使用时），使用基本标准化
            scaler = StandardScaler()
            df[numeric_features] = scaler.fit_transform(df[numeric_features])
            return df

    def create_interaction_features(self, df):
        """
        创建交互特征和衍生特征

        为什么要创建这些特征？
        1. 提高模型的表达能力：单个特征可能不足以捕捉复杂的关系
        2. 引入领域知识：医学和健康相关的知识可以创建更有意义的特征
        3. 非线性关系：某些特征组合比单个特征更有预测力
        4. 降维：将多个相关特征合并为一个更有代表性的特征

        Args:
            df: 原始数据DataFrame

        Returns:
            添加了新特征的DataFrame
        """
        df = df.copy()

        # 1. BMI分类 - 基于WHO标准的医学分类
        # 为什么分分类而不是连续值？
        # - 医学上BMI有明确的分类阈值
        # - 非线性关系：肥胖对糖尿病的影响不是线性的
        df['bmi_category'] = pd.cut(df['bmi'],
                                   bins=[0, 18.5, 24.9, 29.9, 100],
                                   labels=['underweight', 'normal', 'overweight', 'obese'])

        # 2. 年龄分组 - 不同年龄段健康风险不同
        # 为什么要分组？
        # - 年龄对健康的影响是非线性的
        # - 50岁以后糖尿病风险显著增加
        df['age_group'] = pd.cut(df['age'],
                                bins=[0, 30, 45, 60, 100],
                                labels=['young', 'middle', 'senior', 'elderly'])

        # 3. 血压分类 - 基于美国心脏协会标准
        # 正常：<120/80, 升高：120-139/80-89, 高：>=140/90
        df['bp_category'] = np.where(
            (df['systolic_bp'] < 120) & (df['diastolic_bp'] < 80), 'normal',
            np.where(
                (df['systolic_bp'] < 140) & (df['diastolic_bp'] < 90), 'elevated', 'high'
            )
        )

        # 4. 胆固醇比率 - 比单独的LDL和HDL更有预测价值
        # 为什么用比率？
        # - LDL/HDL比率是心血管疾病的重要指标
        # - 比单独看胆固醇总量更能反映风险
        # - 加1e-6避免除零错误
        df['cholesterol_ratio'] = df['ldl_cholesterol'] / (df['hdl_cholesterol'] + 1e-6)

        # 5. 年龄和BMI交互 - 肥胖对老年人的影响更大
        # 为什么要交互特征？
        # - 捕捉特征之间的协同作用
        # - 模型可能难以自动学习复杂的交互关系
        df['age_bmi_interaction'] = df['age'] * df['bmi']

        # 6. 运动和屏幕时间比率 - 生活方式平衡指标
        # 为什么考虑比率？
        # - 反映了生活习惯的整体质量
        # - 高运动量伴随高屏幕时间可能抵消部分益处
        # - 加1避免除零
        df['activity_screen_ratio'] = df['physical_activity_minutes_per_week'] / (df['screen_time_hours_per_day'] + 1)

        # 7. 睡眠质量 - 基于医学建议的7小时标准
        # 为什么用二值而不是连续？
        # - 睡眠不足对健康的影响存在阈值效应
        # - 7小时是大多数成年人健康睡眠的最低要求
        df['sleep_quality_score'] = np.where(df['sleep_hours_per_day'] >= 7, 1, 0)

        # 8. 综合健康风险评分 - 多风险因素的加权组合
        # 权重设置依据：
        # - BMI>30 (肥胖): 权重2, 最强风险因素之一
        # - 年龄>50: 权重1.5, 重要但不是最关键
        # - 家族史: 权重2, 遗传因素很重要
        # - 高血压: 权重1, 重要但不如前两者
        df['health_risk_score'] = (
            (df['bmi'] > 30).astype(int) * 2 +
            (df['age'] > 50).astype(int) * 1.5 +
            (df['family_history_diabetes']).astype(int) * 2 +
            (df['hypertension_history']).astype(int) * 1
        )

        return df

    def create_medical_features(self, df):
        """
        创建医学相关特征

        这些特征基于医学知识和临床实践：
        - 反映身体代谢状态
        - 结合多个指标评估健康风险
        - 基于已知的医学标准

        Args:
            df: 包含基本医学指标的DataFrame

        Returns:
            添加了医学特征的DataFrame
        """
        df = df.copy()

        # 1. 脉压差 - 收缩压减去舒张压
        # 医学意义：
        # - 脉压差大（>60）表示动脉硬化风险高
        # - 是心血管疾病的重要预测因子
        df['pulse_pressure'] = df['systolic_bp'] - df['diastolic_bp']

        # 2. 平均动脉压 - 反映器官灌注压的重要指标
        # 计算公式：舒张压 + 脉压差/3
        # 医学意义：
        # - 正常值约70-100 mmHg
        # - 过高或过低都表示心血管系统异常
        df['mean_arterial_pressure'] = df['diastolic_bp'] + (df['pulse_pressure'] / 3)

        # 3. 总胆固醇与HDL比率
        # 医学标准：
        # - 理想值<3.5
        # - >5.0表示心血管疾病高风险
        df['total_hdl_ratio'] = df['cholesterol_total'] / (df['hdl_cholesterol'] + 1e-6)

        # 4. LDL与HDL比率 - "坏胆固醇"与"好胆固醇"的比值
        # 医学意义：
        # - 比单独看LDL更能评估心血管风险
        # - LDL沉积动脉斑块，HDL清除胆固醇
        df['ldl_hdl_ratio'] = df['ldl_cholesterol'] / (df['hdl_cholesterol'] + 1e-6)

        # 5. 甘油三酯与HDL比率 - 胰岛素抵抗的重要标志
        # 医学研究：
        # - Triglyceride/HDL > 3 提示胰岛素抵抗
        # - 是代谢综合征的组成部分
        # - 与糖尿病风险密切相关
        df['trig_hdl_ratio'] = df['triglycerides'] / (df['hdl_cholesterol'] + 1e-6)

        # 6. 代谢综合征评分 - 基于国际诊断标准
        # 代谢综合征诊断标准（满足5项中的3项即可诊断）：
        # 1) 腹部肥胖：BMI>30（简化版本，标准应测量腰围）
        # 2) 高甘油三酯：Triglyceride/HDL > 3（简化标准）
        # 3) 高血压：收缩压>130或舒张压>85
        # 4) 睡眠不足：<6小时（代谢紊乱相关）
        metabolic_score = 0
        metabolic_score += (df['bmi'] > 30).astype(int)  # 肥胖
        metabolic_score += (df['trig_hdl_ratio'] > 3).astype(int)  # 高甘油三酯/HDL比率
        # 注意：这里的逻辑运算符应该用&而不是|，因为要同时考虑两个条件
        metabolic_score += ((df['systolic_bp'] > 130) | (df['diastolic_bp'] > 85)).astype(int)  # 高血压
        metabolic_score += (df['sleep_hours_per_day'] < 6).astype(int)  # 睡眠不足
        df['metabolic_syndrome_score'] = metabolic_score

        return df

    def create_lifestyle_features(self, df):
        """
        创建生活方式相关特征

        生活方式对糖尿病的影响：
        - 久坐不动增加胰岛素抵抗
        - 不规律作息影响代谢
        - 过度饮酒影响肝脏功能
        - 长时间屏幕时间与肥胖相关

        Args:
            df: 包含生活方式数据的DataFrame

        Returns:
            添加了生活方式特征的DataFrame
        """
        df = df.copy()

        # 1. 运动强度分类 - 基于WHO运动指南
        # WHO推荐：每周至少150分钟中等强度运动
        # 分类标准：
        # - sedentary: 0分钟（久坐）
        # - low: 1-75分钟（低）
        # - moderate: 76-150分钟（中等，达到最低标准）
        # - high: >150分钟（高，超过最低标准）
        df['activity_level'] = pd.cut(
            df['physical_activity_minutes_per_week'],
            bins=[-1, 0, 75, 150, 300],
            labels=['sedentary', 'low', 'moderate', 'high']
        )

        # 2. 饮酒量分类
        # 分类依据：
        # - none: 不饮酒
        # - light: ≤7杯/周（适量）
        # - moderate: 8-14杯/周（中度）
        # - heavy: >14杯/周（重度，增加健康风险）
        df['alcohol_level'] = pd.cut(
            df['alcohol_consumption_per_week'],
            bins=[-1, 0, 7, 14, 30],
            labels=['none', 'light', 'moderate', 'heavy']
        )

        # 3. 屏幕时间分类 - 现代生活方式指标
        # 屏幕时间与健康风险的关系：
        # - low: ≤2小时/天（理想）
        # - moderate: 3-4小时/天（可接受）
        # - high: 5-6小时/天（偏高）
        # - very_high: >6小时/天（高风险）
        df['screen_time_level'] = pd.cut(
            df['screen_time_hours_per_day'],
            bins=[-1, 2, 4, 6, 24],
            labels=['low', 'moderate', 'high', 'very_high']
        )

        # 4. 综合生活方式评分 - 多维度健康行为评估
        # 评分规则（满分5分）：
        # - 充足运动（≥150分钟/周）：+2分（最重要）
        # - 充足睡眠（≥7小时/天）：+1分
        # - 适度屏幕时间（≤4小时/天）：+1分
        # - 适度饮酒（≤7杯/周）：+1分
        # 高分表示健康的生活方式
        lifestyle_score = 0
        lifestyle_score += (df['physical_activity_minutes_per_week'] >= 150).astype(int) * 2
        lifestyle_score += (df['sleep_hours_per_day'] >= 7).astype(int) * 1
        lifestyle_score += (df['screen_time_hours_per_day'] <= 4).astype(int) * 1
        lifestyle_score += (df['alcohol_consumption_per_week'] <= 7).astype(int) * 1
        df['lifestyle_score'] = lifestyle_score

        return df

    def process_data(self, df, is_train=True):
        """
        完整的数据处理流程

        这个方法集成了所有的特征工程步骤：
        1. 创建交互特征
        2. 创建医学特征
        3. 创建生活方式特征
        4. 应用预处理（标准化、编码等）

        Args:
            df: 原始数据DataFrame
            is_train: 是否为训练数据

        Returns:
            处理后的DataFrame
        """
        # 按顺序创建所有特征
        # 顺序很重要：某些特征可能依赖于其他特征
        df = self.create_interaction_features(df)
        df = self.create_medical_features(df)
        df = self.create_lifestyle_features(df)

        if is_train:
            # 训练时需要：
            # 1. 拟合预处理器（学习标准化参数、编码类别等）
            # 2. 应用转换
            self.fit(df)
            transformed_df = self.transform(df)
        else:
            # 测试时只需要：
            # 1. 使用训练好的预处理器进行转换
            # 2. 不能重新fit，否则会造成数据泄露
            transformed_df = self.transform(df)

        return transformed_df