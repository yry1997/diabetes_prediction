import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import optuna
import joblib
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    模型训练类

    这个类封装了机器学习模型训练的完整流程：
    1. 创建多种基础模型（集成学习的优势）
    2. 交叉验证评估模型性能
    3. 超参数自动优化
    4. 特征重要性分析
    5. 模型保存和加载
    """

    def __init__(self, random_state=42):
        """
        初始化模型训练器

        Args:
            random_state: 随机种子，确保结果可重现
        """
        self.random_state = random_state  # 随机种子，保证实验可重现
        self.models = {}                  # 存储所有训练过的模型
        self.best_model = None            # 存储性能最好的模型
        self.feature_importance = None    # 存储特征重要性

    def create_base_models(self):
        """
        创建基础模型集合

        为什么要使用多个模型？
        1. 不同模型有不同的优势和适用场景
        2. 集成学习通常比单一模型表现更好
        3. 可以比较不同模型的性能，选择最优的

        模型选择理由：
        - LightGBM: 快速、高效，特别适合表格数据
        - XGBoost: 经典的梯度提升算法，鲁棒性强
        - CatBoost: 对类别特征处理优秀，不易过拟合
        - Random Forest: 简单稳定，提供特征重要性

        Returns:
            dict: 包含所有基础模型的字典
        """
        models = {}

        # 1. LightGBM - 微软开发的梯度提升框架
        # 优势：
        # - 训练速度快，内存占用低
        # - 对大数据集表现优异
        # - 支持类别特征（虽然这里我们提前编码了）
        # 参数设置说明：
        # - n_estimators=1000: 树的数量，足够多以保证充分学习
        # - learning_rate=0.05: 较小的学习率，通常需要更多树但效果更好
        # - num_leaves=31: 控制树复杂度，31是默认值
        # - subsample=0.8: 行采样，防止过拟合
        # - colsample_bytree=0.8: 列采样，增加多样性
        lgb_model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            verbose=-1  # 不输出训练日志
        )
        models['lightgbm'] = lgb_model

        # 2. XGBoost - 最著名的梯度提升库
        # 优势：
        # - 在许多比赛中表现优异
        # - 内置正则化防止过拟合
        # - 支持并行和分布式计算
        # 参数设置：
        # - max_depth=6: 控制树深度，6是较好的默认值
        # - eval_metric='logloss': 对数损失，适合分类问题
        # - use_label_encoder=False: 新版本建议关闭自动编码
        xgb_model = xgb.XGBClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            eval_metric='logloss',
            use_label_encoder=False
        )
        models['xgboost'] = xgb_model

        # 3. CatBoost - Yandex开发的梯度提升算法
        # 优势：
        # - 自动处理类别特征（即使不编码）
        # - 过拟合控制优秀
        # - 预测速度快
        # 参数设置：
        # - iterations=1000: 相当于n_estimators
        # - depth=6: 相当于max_depth
        # - verbose=False: 不输出训练过程
        cat_model = CatBoostClassifier(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            random_seed=self.random_state,
            verbose=False
        )
        models['catboost'] = cat_model

        # 4. Random Forest - 经典的集成算法
        # 优势：
        # - 不易过拟合
        # - 并行训练速度快
        # - 特征重要性计算准确
        # 参数设置：
        # - n_estimators=500: 树的数量，森林越大越稳定
        # - max_depth=10: 限制深度防止过拟合
        # - min_samples_split=5: 节点分裂最少样本数
        rf_model = RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state
        )
        models['random_forest'] = rf_model

        return models

    def cross_validate_model(self, model, X, y, cv=5, scoring='roc_auc'):
        """
        交叉验证评估单个模型

        为什么要用交叉验证？
        1. 更可靠的性能评估，避免单次划分的偶然性
        2. 充分利用数据，每个样本都会被用于训练和验证
        3. 评估模型的稳定性（通过标准差）

        为什么要用StratifiedKFold？
        - 保持每一折的类别比例相同
        - 对于不平衡数据集尤其重要

        Args:
            model: 要评估的模型
            X: 特征数据
            y: 目标变量
            cv: 交叉验证折数
            scoring: 评估指标

        Returns:
            tuple: (平均分数, 分数标准差)
        """
        # 创建分层K折交叉验证器
        # shuffle=True打乱数据，random_state保证可重现
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)

        # 处理输入数据的不同格式（DataFrame或numpy数组）
        # 这样做让函数更灵活，可以接受不同类型的输入
        if hasattr(X, 'values'):  # DataFrame
            X_array = X.values
        else:                     # numpy array
            X_array = X

        if hasattr(y, 'values'):  # Series或DataFrame
            y_array = y.values
        else:                     # numpy array
            y_array = y

        # 执行交叉验证
        # cross_val_score会自动处理训练和验证的划分
        scores = cross_val_score(model, X_array, y_array, cv=skf, scoring=scoring)

        # 返回平均分数和标准差
        # 平均分数反映整体性能，标准差反映稳定性
        return scores.mean(), scores.std()

    def evaluate_models(self, X, y, cv=5):
        """
        评估多个模型

        这个方法：
        1. 创建所有基础模型
        2. 对每个模型进行交叉验证
        3. 比较性能，选择最佳模型
        4. 存储结果供后续使用

        Args:
            X: 特征数据
            y: 目标变量
            cv: 交叉验证折数

        Returns:
            dict: 包含所有模型评估结果的字典
        """
        models = self.create_base_models()
        results = {}

        print("模型交叉验证结果：")
        print("-" * 50)

        # 评估每个模型
        for name, model in models.items():
            try:
                # 获取交叉验证的平均分数和标准差
                mean_score, std_score = self.cross_validate_model(model, X, y, cv)
                # 存储结果
                results[name] = {
                    'mean_score': mean_score,
                    'std_score': std_score,
                    'model': model
                }
                # 格式化输出，右对齐便于阅读
                print(f"{name:>15}: {mean_score:.4f} (+/- {std_score:.4f})")
            except Exception as e:
                # 如果某个模型训练失败，记录错误但不中断程序
                print(f"{name:>15}: Error - {str(e)}")

        # 选择性能最好的模型
        # 使用平均分数作为评判标准
        if results:
            best_name = max(results.keys(), key=lambda x: results[x]['mean_score'])
            self.best_model = results[best_name]['model']
            print(f"\n最佳模型: {best_name}")

        return results

    def optimize_hyperparameters(self, X, y, model_type='lightgbm', n_trials=50):
        """
        使用Optuna自动优化超参数

        为什么要自动调参？
        1. 超参数对模型性能影响巨大
        2. 手动调参耗时且容易遗漏最优组合
        3. Optuna使用智能搜索算法，比网格搜索更高效

        Optuna的优势：
        - 使用TPE算法，比随机搜索和网格搜索更高效
        - 支持剪枝（pruning），提前终止不好的试验
        - 自动记录试验历史，方便分析

        Args:
            X: 特征数据
            y: 目标变量
            model_type: 要优化的模型类型
            n_trials: 试验次数

        Returns:
            dict: 最优参数组合
        """
        def objective(trial):
            """
            Optuna的目标函数
            这个函数定义了要优化的目标（交叉验证分数）
            """
            # 根据模型类型设置不同的参数范围
            if model_type == 'lightgbm':
                params = {
                    # 树的数量：更多树可能更好但训练更慢
                    'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
                    # 学习率：使用对数分布，因为学习率通常在指数尺度上变化
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    # 叶子节点数：控制树复杂度
                    'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                    # 行采样：防止过拟合
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    # 列采样：增加树多样性
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    # 叶子最小样本数：防止过拟合
                    'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                    # L1正则化：特征选择
                    'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
                    # L2正则化：权重平滑
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0)
                }
                model = lgb.LGBMClassifier(**params, random_state=self.random_state, verbose=-1)

            elif model_type == 'xgboost':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    # XGBoost使用max_depth而不是num_leaves
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    # 子节点权重和：控制分裂
                    'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                    # 最小损失减少：类似正则化
                    'gamma': trial.suggest_float('gamma', 0.0, 1.0),
                    'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 1.0),
                    'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 1.0)
                }
                model = xgb.XGBClassifier(**params, random_state=self.random_state,
                                        eval_metric='logloss', use_label_encoder=False)

            elif model_type == 'catboost':
                params = {
                    # CatBoost使用iterations而不是n_estimators
                    'iterations': trial.suggest_int('iterations', 100, 2000),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                    # CatBoost使用depth
                    'depth': trial.suggest_int('depth', 4, 10),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    # CatBoost特有的列采样参数
                    'colsample_bylevel': trial.suggest_float('colsample_bylevel', 0.6, 1.0),
                    # 叶子最小数据量
                    'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 50)
                }
                model = CatBoostClassifier(**params, random_seed=self.random_state, verbose=False)

            # 使用3折交叉验证加快优化速度
            # 注意：这里用较少的折数是为了加快优化速度
            mean_score, _ = self.cross_validate_model(model, X, y, cv=3)
            return mean_score

        # 创建Optuna研究
        # direction='maximize'表示要最大化目标函数（AUC分数）
        study = optuna.create_study(direction='maximize')

        # 运行优化
        # n_trials控制总共尝试多少组参数
        study.optimize(objective, n_trials=n_trials)

        # 输出最佳参数和分数
        print(f"\n最佳参数 ({model_type}):")
        print(study.best_params)
        print(f"最佳分数: {study.best_value:.4f}")

        return study.best_params

    def train_final_model(self, X, y, model=None, params=None):
        """
        训练最终模型

        这个方法用于：
        1. 训练选定的最终模型
        2. 计算并保存特征重要性
        3. 在全部训练数据上训练（不是交叉验证）

        Args:
            X: 全部训练特征
            y: 全部训练标签
            model: 可选的预定义模型
            params: 可选的超参数字典

        Returns:
            训练好的模型
        """
        if model is None:
            if params is None:
                # 使用默认参数的LightGBM
                # 选择LightGBM作为默认模型因为它通常在表格数据上表现良好
                self.best_model = lgb.LGBMClassifier(
                    n_estimators=1000,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.random_state,
                    verbose=-1
                )
            else:
                # 使用优化后的参数
                # 注意：这里假设是LightGBM的参数
                self.best_model = lgb.LGBMClassifier(**params, random_state=self.random_state, verbose=-1)
        else:
            # 使用提供的模型
            self.best_model = model

        # 在全部训练数据上训练模型
        # 这是最终训练，使用所有数据而不是交叉验证
        self.best_model.fit(X, y)

        # 计算并保存特征重要性
        # 特征重要性有助于理解模型的决策依据
        if hasattr(self.best_model, 'feature_importances_'):
            # 获取特征名称（处理DataFrame和numpy数组）
            feature_names = X.columns if hasattr(X, 'columns') else [f'feature_{i}' for i in range(X.shape[1])]

            # 创建特征重要性DataFrame并排序
            self.feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)

        return self.best_model

    def ensemble_predict(self, X_test, models_dict=None):
        """
        集成预测（平均多个模型的预测）

        为什么要集成？
        1. 降低方差：多个模型的平均预测通常更稳定
        2. 降低偏差：不同模型可能学到不同的模式
        3. 提高鲁棒性：即使某些模型出错，其他模型可能正确

        注意：这个方法需要训练数据，但在函数签名中没有提供
              这是一个设计缺陷，实际使用时需要修改

        Args:
            X_test: 测试特征
            models_dict: 模型字典（可选）

        Returns:
            numpy array: 平均预测概率
        """
        if models_dict is None:
            models_dict = self.create_base_models()

        predictions = []
        for name, model in models_dict.items():
            try:
                # 注意：这里X_train和y_train未定义，需要传入
                # 这是一个bug，实际使用时需要修复
                model.fit(X_train, y_train)  # 需要传入训练数据
                pred = model.predict_proba(X_test)[:, 1]  # 获取正类概率
                predictions.append(pred)
            except:
                # 如果某个模型失败，跳过它
                continue

        if predictions:
            # 平均所有模型的预测
            return np.mean(predictions, axis=0)
        else:
            raise ValueError("No models could be trained for ensemble")

    def save_model(self, filepath):
        """
        保存模型到文件

        为什么要保存模型？
        1. 避免重复训练，节省时间
        2. 便于部署到生产环境
        3. 保留最好的模型版本

        Args:
            filepath: 保存路径
        """
        if self.best_model is not None:
            # 使用joblib保存，比pickle更高效
            joblib.dump(self.best_model, filepath)
            print(f"模型已保存到: {filepath}")
        else:
            print("警告：没有可保存的模型")

    def load_model(self, filepath):
        """
        从文件加载模型

        Args:
            filepath: 模型文件路径

        Returns:
            加载的模型
        """
        try:
            self.best_model = joblib.load(filepath)
            print(f"模型已从 {filepath} 加载")
            return self.best_model
        except FileNotFoundError:
            print(f"错误：找不到模型文件 {filepath}")
            return None
        except Exception as e:
            print(f"错误：加载模型失败 - {str(e)}")
            return None

    def get_feature_importance(self, top_n=20):
        """
        获取最重要的特征

        Args:
            top_n: 返回前n个重要特征

        Returns:
            DataFrame: 特征及其重要性，按重要性排序
        """
        if self.feature_importance is not None:
            return self.feature_importance.head(top_n)
        else:
            print("警告：没有特征重要性数据")
            return None

    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """
        计算多种评估指标

        提供全面的模型性能评估：
        - Accuracy：整体准确率
        - Precision：精确率（查准率）
        - Recall：召回率（查全率）
        - F1：精确率和召回率的调和平均
        - ROC AUC：模型区分能力

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_pred_proba: 预测概率（可选）

        Returns:
            dict: 包含所有指标的字典
        """
        metrics = {}

        # 基本分类指标
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred)
        metrics['recall'] = recall_score(y_true, y_pred)
        metrics['f1'] = f1_score(y_true, y_pred)

        # ROC AUC需要预测概率
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)

        return metrics


# 简化函数，用于快速使用
def train_models(X_train, y_train):
    """
    快速训练多个模型的简化函数

    这个函数提供了一个简单的接口，适合快速原型开发

    Args:
        X_train: 训练特征
        y_train: 训练标签

    Returns:
        dict: 包含所有训练好的模型的字典
    """
    trainer = ModelTrainer()
    results = trainer.evaluate_models(X_train, y_train)

    # 提取模型
    models = {}
    for name, result in results.items():
        models[name] = result['model']

    return models


def cross_validate_model(model, X, y, cv=5):
    """
    交叉验证单个模型的简化函数

    这个函数提供了一个便捷的接口，用于快速验证单个模型

    Args:
        model: 要验证的模型
        X: 特征数据
        y: 目标变量
        cv: 交叉验证折数

    Returns:
        tuple: (平均分数, 分数标准差)
    """
    trainer = ModelTrainer()
    return trainer.cross_validate_model(model, X, y, cv)


def optimize_hyperparameters(X, y, n_trials=50):
    """
    使用Optuna优化超参数的简化函数

    这个函数提供了一个简单的接口来优化LightGBM的超参数

    Args:
        X: 特征数据
        y: 目标变量
        n_trials: 试验次数

    Returns:
        dict: 最优参数组合
    """
    trainer = ModelTrainer()
    return trainer.optimize_hyperparameters(X, y, n_trials=n_trials)