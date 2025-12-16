import pandas as pd
import numpy as np
import argparse
import sys
import os
import joblib

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.feature_engineering import FeatureEngineer
import warnings
warnings.filterwarnings('ignore')


def load_model(model_path):
    """加载训练好的模型"""
    try:
        model = joblib.load(model_path)
        print(f"模型加载成功: {model_path}")
        return model
    except FileNotFoundError:
        print(f"错误: 模型文件未找到 - {model_path}")
        sys.exit(1)
    except Exception as e:
        print(f"错误: 加载模型失败 - {e}")
        sys.exit(1)


def load_test_data(data_path, file_suffix='_test.csv'):
    """加载测试数据"""
    try:
        # 尝试不同的文件名格式
        possible_paths = [
            f'{data_path}/test.csv',
            f'{data_path}/test{file_suffix}',
            f'{data_path}/X_test.csv'
        ]

        for path in possible_paths:
            if os.path.exists(path):
                test = pd.read_csv(path)
                print(f"测试数据加载成功: {path}")
                print(f"测试集大小: {test.shape}")
                return test

        raise FileNotFoundError("未找到测试数据文件")
    except Exception as e:
        print(f"错误: 加载测试数据失败 - {e}")
        sys.exit(1)


def preprocess_data(test_df, fe=None, fit_fe=False):
    """预处理数据"""
    if fe is None:
        fe = FeatureEngineer()

    # 创建特征
    print("创建特征...")
    test_features = fe.create_interaction_features(test_df)
    test_features = fe.create_medical_features(test_features)
    test_features = fe.create_lifestyle_features(test_features)

    # 获取特征列
    exclude_cols = ['id', 'diagnosed_diabetes']
    feature_cols = [col for col in test_features.columns if col not in exclude_cols]

    # 处理分类特征
    categorical_cols = test_features[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()
    for col in categorical_cols:
        test_features[col] = test_features[col].astype(str)

    # 这里需要与训练时使用相同的编码器
    # 在实际应用中，应该保存训练时的编码器
    from sklearn.preprocessing import LabelEncoder
    for col in categorical_cols:
        le = LabelEncoder()
        test_features[col] = le.fit_transform(test_features[col])

    return test_features[feature_cols], feature_cols


def predict_with_model(model, X_test):
    """使用模型进行预测"""
    print("进行预测...")
    try:
        # 获取预测概率
        if hasattr(model, 'predict_proba'):
            predictions = model.predict_proba(X_test)[:, 1]
        else:
            # 如果模型没有predict_proba方法，使用predict
            predictions = model.predict(X_test)

        print(f"预测完成，预测范围: [{predictions.min():.4f}, {predictions.max():.4f}]")
        return predictions
    except Exception as e:
        print(f"预测失败: {e}")
        sys.exit(1)


def create_submission(test_ids, predictions, threshold=0.5, output_file='submission.csv'):
    """创建提交文件"""
    # 转换为二分类
    binary_predictions = (predictions > threshold).astype(int)

    # 创建DataFrame
    submission = pd.DataFrame({
        'id': test_ids,
        'diagnosed_diabetes': binary_predictions
    })

    # 保存文件
    submission.to_csv(output_file, index=False)
    print(f"\n提交文件已保存: {output_file}")

    # 显示统计信息
    print("\n预测统计:")
    print(f"阳性样本比例: {binary_predictions.mean():.2%}")
    print(f"阴性样本比例: {(1-binary_predictions.mean()):.2%}")

    # 显示预测分布
    print("\n预测分布:")
    print(submission['diagnosed_diabetes'].value_counts())

    return submission


def main(args):
    """主函数"""
    print("=" * 60)
    print("糖尿病预测 - 模型推理")
    print("=" * 60)

    # 加载模型
    model = load_model(args.model)

    # 加载测试数据
    test_df = load_test_data(args.data_path)

    # 预处理数据
    if args.use_saved_features:
        # 如果有保存的特征文件
        try:
            X_test = pd.read_csv(args.feature_file)
            print(f"加载保存的特征: {args.feature_file}")
        except:
            print("未找到特征文件，将重新生成特征...")
            X_test, _ = preprocess_data(test_df)
    else:
        X_test, feature_cols = preprocess_data(test_df)

    # 进行预测
    predictions = predict_with_model(model, X_test)

    # 创建提交文件
    submission = create_submission(
        test_df['id'] if 'id' in test_df.columns else range(len(predictions)),
        predictions,
        threshold=args.threshold,
        output_file=args.output
    )

    # 保存概率预测（可选）
    if args.save_probs:
        probs_file = args.output.replace('.csv', '_probs.csv')
        probs_df = pd.DataFrame({
            'id': test_df['id'] if 'id' in test_df.columns else range(len(predictions)),
            'probability': predictions
        })
        probs_df.to_csv(probs_file, index=False)
        print(f"概率预测已保存: {probs_file}")

    print("\n预测完成!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="糖尿病预测 - 模型推理")

    # 必需参数
    parser.add_argument('--model', type=str, required=True,
                       help='训练好的模型文件路径')

    # 数据参数
    parser.add_argument('--data_path', type=str, default='data',
                       help='测试数据路径')
    parser.add_argument('--output', type=str, default='submission.csv',
                       help='输出提交文件名')
    parser.add_argument('--feature_file', type=str, default='test_features.csv',
                       help='保存的测试特征文件（可选）')

    # 预测参数
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='分类阈值')

    # 选项
    parser.add_argument('--use_saved_features', action='store_true',
                       help='使用预先保存的特征文件')
    parser.add_argument('--save_probs', action='store_true',
                       help='保存预测概率')

    args = parser.parse_args()

    main(args)