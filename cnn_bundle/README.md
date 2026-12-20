# Fashion-MNIST CNN bundle

This folder contains the trained CNN checkpoint and the code to train and
evaluate it again. Dataset files and preprocessed data are intentionally
excluded.

## Set up the data

From this folder, install the dependencies listed in `requirements.txt`, then
run:

```powershell
python fashion_project\preprocess.py
```

This downloads Fashion-MNIST and creates the train/validation/test data under
`fashion_project\data\`. Those generated files are not included in this bundle.

## Train and evaluate

From this folder, run:

```powershell
python train_cnn.py --tag fashion_mnist
```

The script selects the best checkpoint using validation accuracy and evaluates
the test split once. It saves the checkpoint, metrics, and plots in this folder.

The supplied `cnn_fashion_mnist.pt` is the model trained for 30 epochs; its
held-out test accuracy was 92.84%.
