import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from pathlib import Path

class SoilAnalysisModel:
    def __init__(self, data_path="data/sample_soil_dataset.csv"):
        self.data_path = data_path
        self.model = None
        self.label_encoders = {}
        self.class_names = {}
        self.history = None
        
    def load_and_prepare_data(self):
        """Load and prepare the dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(self.data_path)
        
        # Create dummy images directory if it doesn't exist
        os.makedirs("dataset/images", exist_ok=True)
        
        # Create dummy images for training (since we don't have actual images)
        self._create_dummy_images()
        
        print(f"Dataset loaded: {len(self.df)} samples")
        print(f"Soil types: {self.df['soil_type'].unique()}")
        print(f"Crop types: {self.df['recommended_crops'].nunique()} unique crop combinations")
        print(f"Pesticide types: {self.df['recommended_pesticides'].nunique()} unique pesticide combinations")
        
        return self.df
    
    def _create_dummy_images(self):
        """Create dummy images for training since we don't have actual soil images"""
        from PIL import Image
        import random
        
        for idx, row in self.df.iterrows():
            img_path = f"dataset/images/soil_{idx+1}.jpg"
            if not os.path.exists(img_path):
                # Create a random colored image based on soil type
                colors = {
                    'Red': (139, 69, 19),
                    'Black': (64, 64, 64),
                    'Sandy': (238, 203, 173),
                    'Clayey': (160, 82, 45),
                    'Loamy': (139, 90, 43),
                    'Peaty': (101, 67, 33),
                    'Saline': (245, 245, 220)
                }
                
                color = colors.get(row['soil_type'], (128, 128, 128))
                # Add some variation
                variation = random.randint(-20, 20)
                color = tuple(max(0, min(255, c + variation)) for c in color)
                
                img = Image.new('RGB', (224, 224), color)
                img.save(img_path)
    
    def prepare_data_generators(self, test_size=0.2, val_size=0.2):
        """Prepare data generators for training, validation, and testing"""
        # Split data
        train_df, temp_df = train_test_split(
            self.df, test_size=test_size + val_size, 
            stratify=self.df['soil_type'], random_state=42
        )
        
        val_df, test_df = train_test_split(
            temp_df, test_size=test_size/(test_size + val_size),
            stratify=temp_df['soil_type'], random_state=42
        )
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            shear_range=0.2
        )
        
        # No augmentation for validation and test
        val_datagen = ImageDataGenerator(rescale=1./255)
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        self.train_generator = train_datagen.flow_from_dataframe(
            train_df,
            x_col='image_path',
            y_col='soil_type',
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            shuffle=True
        )
        
        self.val_generator = val_datagen.flow_from_dataframe(
            val_df,
            x_col='image_path',
            y_col='soil_type',
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            shuffle=False
        )
        
        self.test_generator = test_datagen.flow_from_dataframe(
            test_df,
            x_col='image_path',
            y_col='soil_type',
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            shuffle=False
        )
        
        # Store class names
        self.class_names = self.train_generator.class_indices
        print(f"Class names: {self.class_names}")
        
        return train_df, val_df, test_df
    
    def build_model(self, num_classes):
        """Build the transfer learning model"""
        print("Building model...")
        
        # Load pre-trained ResNet50
        base_model = ResNet50(
            weights='imagenet', 
            include_top=False, 
            input_shape=(224, 224, 3)
        )
        
        # Freeze base layers
        base_model.trainable = False
        
        # Add custom layers
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dense(512, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        output = Dense(num_classes, activation='softmax')(x)
        
        # Create model
        self.model = Model(inputs=base_model.input, outputs=output)
        
        # Compile model
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        print("Model built successfully!")
        return self.model
    
    def train_model(self, epochs=50):
        """Train the model"""
        print("Starting training...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            self.train_generator,
            validation_data=self.val_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def evaluate_model(self):
        """Evaluate the model on test data"""
        print("Evaluating model...")
        
        # Evaluate on test set
        test_loss, test_acc, test_top3_acc = self.model.evaluate(
            self.test_generator, verbose=1
        )
        
        print(f"Test Accuracy: {test_acc:.4f}")
        print(f"Test Top-3 Accuracy: {test_top3_acc:.4f}")
        
        return test_loss, test_acc, test_top3_acc
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()
    
    def save_model(self, model_path="models"):
        """Save the trained model and metadata"""
        os.makedirs(model_path, exist_ok=True)
        
        # Save model
        self.model.save(f"{model_path}/soil_classification_model.h5")
        
        # Save class names and metadata
        metadata = {
            'class_names': self.class_names,
            'num_classes': len(self.class_names),
            'input_shape': (224, 224, 3)
        }
        
        with open(f"{model_path}/model_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Model saved to {model_path}/")
    
    def load_model(self, model_path="models"):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(f"{model_path}/soil_classification_model.h5")
        
        with open(f"{model_path}/model_metadata.json", 'r') as f:
            metadata = json.load(f)
            self.class_names = metadata['class_names']
        
        print("Model loaded successfully!")
        return self.model

def main():
    """Main training function"""
    # Initialize model
    soil_model = SoilAnalysisModel()
    
    # Load and prepare data
    df = soil_model.load_and_prepare_data()
    
    # Prepare data generators
    train_df, val_df, test_df = soil_model.prepare_data_generators()
    
    # Build model
    num_classes = len(soil_model.class_names)
    model = soil_model.build_model(num_classes)
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Train model
    history = soil_model.train_model(epochs=50)
    
    # Evaluate model
    test_loss, test_acc, test_top3_acc = soil_model.evaluate_model()
    
    # Plot training history
    soil_model.plot_training_history()
    
    # Save model
    soil_model.save_model()
    
    print("\nTraining completed successfully!")
    print(f"Final Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    main()
