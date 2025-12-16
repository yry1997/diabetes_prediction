# 完整的带注释版本，可以作为参考
# 主要部分已经在原文件中注释，这里补充剩余部分

# 在main函数中继续（从第186行开始）

# 6. 初始化模型训练器
print("\n=== 模型训练 ===")
trainer = ModelTrainer(random_state=42)

# 7. 模型评估（可选）
if args.evaluate:
    """
    为什么要评估多个模型？
    - 了解不同模型在这个数据集上的表现
    - 选择最适合的模型进行后续优化
    - 某些模型可能对特定类型的特征更敏感
    """
    results = trainer.evaluate_models(X_train, y_train, cv=args.cv)
    print("\n模型评估完成")

# 8. 超参数优化（可选）
if args.optimize:
    """
    为什么要做超参数优化？
    - 默认参数可能不是最优的
    - 不同的数据集需要不同的参数配置
    - 自动化搜索比手动调参更高效
    """
    print(f"\n=== 超参数优化 ({args.trials} 次试验) ===")
    best_params = trainer.optimize_hyperparameters(
        X_train, y_train,
        model_type=args.model_type,  # 默认优化LightGBM
        n_trials=args.trials
    )
else:
    best_params = None

# 9. 训练最终模型
print("\n=== 训练最终模型 ===")
"""
在全部数据上训练最终模型：
- 使用交叉验证选择的最优模型或参数
- 在全部训练数据上训练（不是交叉验证）
- 这样可以充分利用所有数据
"""
final_model = trainer.train_final_model(X_train, y_train, params=best_params)

# 10. 特征重要性分析
feature_importance = trainer.get_feature_importance(top_n=20)
if feature_importance is not None:
    print("\n前20个重要特征:")
    print(feature_importance)

# 11. 保存模型（可选）
if args.save_model:
    """
    为什么要保存模型？
    - 避免每次都需要重新训练
    - 可以用于后续的预测或部署
    - 保存最佳版本，方便回溯
    """
    model_path = f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
    trainer.save_model(model_path)

# 12. 预测测试集
print("\n=== 生成预测 ===")
# 使用训练好的模型预测测试集的概率
# predict_proba返回两个概率：[负类概率, 正类概率]
predictions = final_model.predict_proba(X_test)[:, 1]

# 13. 创建提交文件
submission = pd.DataFrame({
    'id': test['id'],
    'diagnosed_diabetes': predictions
})

# 14. 转换为二分类
"""
为什么需要转换？
- 比赛要求提交0/1的预测，而不是概率
- 使用阈值将概率转换为类别
- 0.5是默认阈值，但可以根据需要调整
"""
threshold = args.threshold
submission['diagnosed_diabetes'] = (submission['diagnosed_diabetes'] > threshold).astype(int)

# 15. 保存提交文件
submission_file = args.output
submission.to_csv(submission_file, index=False)
print(f"提交文件已保存: {submission_file}")

# 16. 显示预测分布
"""
为什么要查看预测分布？
- 检查模型是否偏向某一类
- 了解阈值选择是否合理
- 发现潜在的异常情况
"""
print("\n预测分布:")
print(submission['diagnosed_diabetes'].value_counts(normalize=True))

# 17. 验证集评估（可选）
if args.validate:
    """
    为什么要用验证集？
    - 在提交前了解模型在未知数据上的表现
    - 检测过拟合
    - 调整超参数和阈值
    """
    from sklearn.model_selection import train_test_split
    # 划分训练集和验证集，保持类别比例
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train  # 保持类别分布
    )

    # 在训练集上训练新模型
    val_model = type(final_model)(**final_model.get_params())
    val_model.fit(X_tr, y_tr)

    # 在验证集上预测
    val_pred = val_model.predict_proba(X_val)[:, 1]
    val_auc = trainer.calculate_metrics(
        y_val,
        (val_pred > 0.5).astype(int),
        val_pred
    )['roc_auc']
    print(f"\n验证集 AUC: {val_auc:.4f}")

print("\n训练完成!")