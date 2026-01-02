from modules.preprocessor import PreProcessor
from modules.train import Training

preprocessor = PreProcessor(
    file_path="data/adult.csv",
    used_columns=[
        "age",
        "education",
        "relationship",
        "marital.status",
        "sex",
        "native.country",
        "income"   
    ]
)
train_loader, val_loader = preprocessor.pre_processing()

train_module = Training(
    input_dim=train_loader.dataset[0][0].shape[0],
    output_dim=1
)
if __name__ == '__main__':
    train_module.run(epochs=500, training_loader=train_loader, validation_loader=val_loader)