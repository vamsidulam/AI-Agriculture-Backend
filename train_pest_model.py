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
import random

class PestIdentificationModel:
    def __init__(self, data_path="data/sample_pest_dataset.csv"):
        self.data_path = data_path
        self.model = None
        self.label_encoders = {}
        self.class_names = {}
        self.history = None
        self.pest_recommendations = {}
        
    def load_and_prepare_data(self):
        """Load and prepare the pest dataset"""
        print("Loading pest dataset...")
        self.df = pd.read_csv(self.data_path)
        
        # Create dummy images directory if it doesn't exist
        os.makedirs("dataset/pests", exist_ok=True)
        
        # Create dummy images for training (since we don't have actual pest images)
        self._create_dummy_pest_images()
        
        print(f"Dataset loaded: {len(self.df)} samples")
        print(f"Pest types: {self.df['pest_name'].unique()}")
        print(f"Crop types: {self.df['affected_crops'].nunique()} unique crop combinations")
        print(f"Pesticide types: {self.df['recommended_pesticides'].nunique()} unique pesticide combinations")
        
        return self.df
    
    def _create_dummy_pest_images(self):
        """Create dummy images for training since we don't have actual pest images"""
        from PIL import Image, ImageDraw
        import random
        
        # Define colors and patterns for different pest types
        pest_visuals = {
            'Aphid': {'color': (0, 255, 0), 'pattern': 'dots'},  # Green dots
            'Leafhopper': {'color': (255, 165, 0), 'pattern': 'lines'},  # Orange lines
            'Caterpillar': {'color': (0, 255, 0), 'pattern': 'curved'},  # Green curved
            'Whitefly': {'color': (255, 255, 255), 'pattern': 'dots'},  # White dots
            'Mite': {'color': (255, 0, 0), 'pattern': 'tiny'},  # Red tiny
            'Bollworm': {'color': (139, 69, 19), 'pattern': 'oval'},  # Brown oval
            'Stem Borer': {'color': (160, 82, 45), 'pattern': 'lines'},  # Brown lines
            'Jassid': {'color': (255, 215, 0), 'pattern': 'triangular'},  # Gold triangular
            'Red Spider Mite': {'color': (255, 0, 0), 'pattern': 'web'},  # Red web
            'Rice Weevil': {'color': (101, 67, 33), 'pattern': 'oval'}  # Dark brown oval
        }
        
        for idx, row in self.df.iterrows():
            img_path = f"dataset/pests/pest_{idx+1}.jpg"
            if not os.path.exists(img_path):
                # Create a 224x224 image
                img = Image.new('RGB', (224, 224), color=(240, 240, 240))  # Light gray background
                draw = ImageDraw.Draw(img)
                
                pest_type = row['pest_name']
                visual = pest_visuals.get(pest_type, {'color': (128, 128, 128), 'pattern': 'dots'})
                
                # Draw pest-like patterns based on type
                if visual['pattern'] == 'dots':
                    for _ in range(random.randint(5, 15)):
                        x = random.randint(20, 204)
                        y = random.randint(20, 204)
                        size = random.randint(3, 8)
                        draw.ellipse([x-size, y-size, x+size, y+size], fill=visual['color'])
                
                elif visual['pattern'] == 'lines':
                    for _ in range(random.randint(3, 8)):
                        x1 = random.randint(20, 204)
                        y1 = random.randint(20, 204)
                        x2 = x1 + random.randint(20, 40)
                        y2 = y1 + random.randint(-10, 10)
                        draw.line([x1, y1, x2, y2], fill=visual['color'], width=random.randint(2, 5))
                
                elif visual['pattern'] == 'curved':
                    for _ in range(random.randint(2, 5)):
                        x = random.randint(30, 194)
                        y = random.randint(30, 194)
                        size = random.randint(15, 30)
                        draw.arc([x-size, y-size, x+size, y+size], 0, 180, fill=visual['color'], width=3)
                
                elif visual['pattern'] == 'oval':
                    for _ in range(random.randint(2, 6)):
                        x = random.randint(30, 194)
                        y = random.randint(30, 194)
                        w = random.randint(20, 40)
                        h = random.randint(10, 20)
                        draw.ellipse([x-w, y-h, x+w, y+h], fill=visual['color'])
                
                elif visual['pattern'] == 'triangular':
                    for _ in range(random.randint(2, 5)):
                        x = random.randint(30, 194)
                        y = random.randint(30, 194)
                        size = random.randint(15, 25)
                        points = [(x, y-size), (x-size, y+size), (x+size, y+size)]
                        draw.polygon(points, fill=visual['color'])
                
                elif visual['pattern'] == 'web':
                    for _ in range(random.randint(1, 3)):
                        x = random.randint(50, 174)
                        y = random.randint(50, 174)
                        size = random.randint(20, 40)
                        # Draw web-like pattern
                        for angle in range(0, 360, 30):
                            x2 = x + int(size * np.cos(np.radians(angle)))
                            y2 = y + int(size * np.sin(np.radians(angle)))
                            draw.line([x, y, x2, y2], fill=visual['color'], width=1)
                
                elif visual['pattern'] == 'tiny':
                    for _ in range(random.randint(10, 25)):
                        x = random.randint(10, 214)
                        y = random.randint(10, 214)
                        size = random.randint(1, 3)
                        draw.ellipse([x-size, y-size, x+size, y+size], fill=visual['color'])
                
                img.save(img_path)
    
    def prepare_data_generators(self, test_size=0.2, val_size=0.2):
        """Prepare data generators for training, validation, and testing"""
        # Split data
        train_df, temp_df = train_test_split(
            self.df, test_size=test_size + val_size, 
            stratify=self.df['pest_name'], random_state=42
        )
        
        val_df, test_df = train_test_split(
            temp_df, test_size=test_size/(test_size + val_size),
            stratify=temp_df['pest_name'], random_state=42
        )
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            shear_range=0.2,
            width_shift_range=0.1,
            height_shift_range=0.1
        )
        
        # No augmentation for validation and test
        val_datagen = ImageDataGenerator(rescale=1./255)
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Create generators
        self.train_generator = train_datagen.flow_from_dataframe(
            train_df,
            x_col='image_path',
            y_col='pest_name',
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            shuffle=True
        )
        
        self.val_generator = val_datagen.flow_from_dataframe(
            val_df,
            x_col='image_path',
            y_col='pest_name',
            target_size=(224, 224),
            batch_size=16,
            class_mode='categorical',
            shuffle=False
        )
        
        self.test_generator = test_datagen.flow_from_dataframe(
            test_df,
            x_col='image_path',
            y_col='pest_name',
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
        print("Building pest identification model...")
        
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
        print("Starting pest identification training...")
        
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
        print("Evaluating pest identification model...")
        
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
        axes[0].set_title('Pest Identification Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Pest Identification Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('pest_training_history.png')
        plt.show()
    
    def prepare_pest_recommendations(self):
        """Prepare pest recommendations based on dataset"""
        self.pest_recommendations = {}
        
        for pest_name in self.df['pest_name'].unique():
            pest_data = self.df[self.df['pest_name'] == pest_name]
            
            # Get unique crops and pesticides
            crops = set()
            pesticides = set()
            
            for _, row in pest_data.iterrows():
                if pd.notna(row['affected_crops']):
                    crops.update([crop.strip() for crop in str(row['affected_crops']).split(',')])
                if pd.notna(row['recommended_pesticides']):
                    pesticides.update([pest.strip() for pest in str(row['recommended_pesticides']).split(',')])
            
            # Get pest information
            pest_info = self._get_pest_info(pest_name)
            
            self.pest_recommendations[pest_name] = {
                'affected_crops': list(crops),
                'recommended_pesticides': list(pesticides),
                'pest_info': pest_info
            }
    
    def _get_pest_info(self, pest_name):
        """Get detailed information about a specific pest"""
        pest_info = {
            'Aphid': {
                'description': 'Small, soft-bodied insects that feed on plant sap',
                'damage': 'Yellowing leaves, stunted growth, honeydew secretion',
                'lifecycle': 'Rapid reproduction, multiple generations per year',
                'prevention': 'Regular monitoring, beneficial insects, resistant varieties'
            },
            'Leafhopper': {
                'description': 'Small, wedge-shaped insects that jump when disturbed',
                'damage': 'Yellowing, stippling, leaf curling, virus transmission',
                'lifecycle': 'Egg to adult in 2-4 weeks, multiple generations',
                'prevention': 'Weed control, reflective mulches, early planting'
            },
            'Caterpillar': {
                'description': 'Larval stage of butterflies and moths',
                'damage': 'Chewing damage, defoliation, fruit boring',
                'lifecycle': 'Egg, larva, pupa, adult stages',
                'prevention': 'Hand picking, Bt sprays, pheromone traps'
            },
            'Whitefly': {
                'description': 'Small, white, moth-like insects on leaf undersides',
                'damage': 'Yellowing, wilting, sooty mold, virus transmission',
                'lifecycle': 'Egg to adult in 2-3 weeks',
                'prevention': 'Yellow sticky traps, reflective mulches, beneficial insects'
            },
            'Mite': {
                'description': 'Tiny arachnids, often red or yellow',
                'damage': 'Stippling, webbing, leaf drop, reduced yield',
                'lifecycle': 'Egg to adult in 5-7 days, rapid reproduction',
                'prevention': 'Regular monitoring, miticides, predatory mites'
            },
            'Bollworm': {
                'description': 'Caterpillar that feeds on cotton bolls and other crops',
                'damage': 'Holes in fruits, reduced quality, yield loss',
                'lifecycle': 'Multiple generations, overwinters as pupa',
                'prevention': 'Bt cotton, pheromone traps, timely spraying'
            },
            'Stem Borer': {
                'description': 'Caterpillar that bores into plant stems',
                'damage': 'Dead hearts, stem breakage, reduced yield',
                'lifecycle': 'Egg to adult in 4-6 weeks',
                'prevention': 'Resistant varieties, proper timing, cultural practices'
            },
            'Jassid': {
                'description': 'Small, wedge-shaped leafhoppers',
                'damage': 'Yellowing, leaf curling, reduced photosynthesis',
                'lifecycle': 'Egg to adult in 2-3 weeks',
                'prevention': 'Weed control, reflective mulches, early detection'
            },
            'Red Spider Mite': {
                'description': 'Tiny red mites that spin webs',
                'damage': 'Stippling, webbing, leaf drop, reduced yield',
                'lifecycle': 'Rapid reproduction in hot, dry conditions',
                'prevention': 'Humidity control, predatory mites, miticides'
            },
            'Rice Weevil': {
                'description': 'Small beetle that infests stored grains',
                'damage': 'Holes in grains, reduced quality, storage loss',
                'lifecycle': 'Egg to adult in 4-6 weeks',
                'prevention': 'Proper storage, fumigation, temperature control'
            }
        }
        
        return pest_info.get(pest_name, {
            'description': 'Agricultural pest affecting crops',
            'damage': 'Various types of crop damage',
            'lifecycle': 'Multiple life stages',
            'prevention': 'Integrated pest management practices'
        })
    
    def save_model(self, model_path="models"):
        """Save the trained model and metadata"""
        os.makedirs(model_path, exist_ok=True)
        
        # Save model
        self.model.save(f"{model_path}/pest_identification_model.h5")
        
        # Save class names and metadata
        metadata = {
            'class_names': self.class_names,
            'num_classes': len(self.class_names),
            'input_shape': (224, 224, 3),
            'pest_recommendations': self.pest_recommendations
        }
        
        with open(f"{model_path}/pest_model_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Pest model saved to {model_path}/")
    
    def load_model(self, model_path="models"):
        """Load a trained model"""
        self.model = tf.keras.models.load_model(f"{model_path}/pest_identification_model.h5")
        
        with open(f"{model_path}/pest_model_metadata.json", 'r') as f:
            metadata = json.load(f)
            self.class_names = metadata['class_names']
            self.pest_recommendations = metadata.get('pest_recommendations', {})
        
        print("Pest model loaded successfully!")
        return self.model

def main():
    """Main training function"""
    # Initialize model
    pest_model = PestIdentificationModel()
    
    # Load and prepare data
    df = pest_model.load_and_prepare_data()
    
    # Prepare pest recommendations
    pest_model.prepare_pest_recommendations()
    
    # Prepare data generators
    train_df, val_df, test_df = pest_model.prepare_data_generators()
    
    # Build model
    num_classes = len(pest_model.class_names)
    model = pest_model.build_model(num_classes)
    
    # Print model summary
    print("\nPest Identification Model Summary:")
    model.summary()
    
    # Train model
    history = pest_model.train_model(epochs=50)
    
    # Evaluate model
    test_loss, test_acc, test_top3_acc = pest_model.evaluate_model()
    
    # Plot training history
    pest_model.plot_training_history()
    
    # Save model
    pest_model.save_model()
    
    print("\nPest identification training completed successfully!")
    print(f"Final Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    main()
