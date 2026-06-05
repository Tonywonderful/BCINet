import matplotlib.pyplot as plt
import os
import json


class TrainingVisualizer:
    def __init__(self, dataset_names, save_dir):
        """
        初始化可视化器
        :param dataset_names: 列表，例如 ['CVC-ClinicDB', 'Kvasir', ...]
        :param save_dir: 图片和数据保存的路径
        """
        self.dataset_names = dataset_names
        self.save_dir = save_dir

        # 确保保存目录存在
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # 初始化字典，结构: {'Dice': {'Kvasir': [], ...}, 'IoU': {'Kvasir': [], ...}}
        self.metrics = {
            'Dice': {name: [] for name in dataset_names},
            'IoU': {name: [] for name in dataset_names},
            'MAE': {name: [] for name in dataset_names},
            'WFM': {name: [] for name in dataset_names}
        }

    def update(self, metric_name, dataset_name, value):
        """
        更新指标数据
        :param metric_name: 'Dice', 'IoU', 'MAE', or 'WFM'
        :param dataset_name: 数据集名称
        :param value: 当前 epoch 的数值
        """
        if metric_name in self.metrics and dataset_name in self.metrics[metric_name]:
            self.metrics[metric_name][dataset_name].append(value)

    def save_plots(self):
        """
        根据当前记录的数据画图并保存
        """
        # 设置 matplotlib 后端，防止在无界面的服务器上报错
        plt.switch_backend('agg')

        for metric_name, datasets_data in self.metrics.items():
            plt.figure(figsize=(10, 6))
            has_data = False

            for ds_name, values in datasets_data.items():
                if len(values) > 0:
                    epochs = range(1, len(values) + 1)
                    plt.plot(epochs, values, label=ds_name)
                    has_data = True

            if has_data:
                plt.title(f'Training {metric_name} Curve')
                plt.xlabel('Epochs')
                plt.ylabel(metric_name)
                plt.legend()
                plt.grid(True)

                # 保存图片
                save_path = os.path.join(self.save_dir, f'{metric_name}_curve.png')
                plt.savefig(save_path)
                print(f"Saved plot to {save_path}")

            plt.close()  # 关闭画布释放内存

    def save_logs(self):
        """
        (可选) 将数据保存为 JSON 文件，防止程序中断数据丢失
        """
        log_path = os.path.join(self.save_dir, 'metrics_log.json')
        with open(log_path, 'w') as f:
            json.dump(self.metrics, f, indent=4)