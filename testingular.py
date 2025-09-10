import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Check directory structure
data_dir = "C:/Users/bjong/Downloads/idontwannadothis/dataset"
print("=== Manual Directory Check ===")

classes = ['1', '2', '3', '4', '5', '6', '7', '8', '9', 'gutter', 'spare', 'strike']
total_images = 0

for cls in classes:
    folder_path = f"{data_dir}/{cls}"
    if os.path.exists(folder_path):
        all_files = os.listdir(folder_path)
        image_files = [f for f in all_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]
        print(f"{cls}: {len(image_files)} images")
        total_images += len(image_files)
        
        # Show some file names for debugging
        if len(image_files) > 0:
            print(f"  Sample files: {image_files[:3]}")
        if len(all_files) != len(image_files):
            non_images = [f for f in all_files if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff'))]
            print(f"  Non-image files: {non_images}")
    else:
        print(f"{cls}: FOLDER DOES NOT EXIST")

print(f"\nTotal images found manually: {total_images}")

# Check what ImageDataGenerator sees
print("\n=== ImageDataGenerator Check ===")

datagen = ImageDataGenerator(rescale=1.0/255, validation_split=0.2)

try:
    # Try without validation split first
    print("Testing without validation split...")
    test_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        batch_size=32,
        class_mode="categorical",
        shuffle=False
    )
    
    print(f"Classes found by generator: {test_generator.num_classes}")
    print(f"Total samples: {test_generator.samples}")
    print(f"Class indices: {test_generator.class_indices}")
    
    # Now try with validation split
    print("\nTesting with validation split...")
    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        batch_size=32,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )
    
    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        batch_size=32,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Training classes: {train_gen.num_classes}")
    print(f"Training class indices: {train_gen.class_indices}")
    
except Exception as e:
    print(f"Error with ImageDataGenerator: {e}")
    import traceback
    traceback.print_exc()

# Additional checks
print("\n=== Additional Checks ===")
print(f"Directory exists: {os.path.exists(data_dir)}")
print(f"Directory is readable: {os.access(data_dir, os.R_OK)}")

# Check for hidden files or permission issues
print("\nAll items in dataset directory:")
try:
    all_items = os.listdir(data_dir)
    for item in all_items:
        item_path = os.path.join(data_dir, item)
        is_dir = os.path.isdir(item_path)
        print(f"  {item} - {'DIR' if is_dir else 'FILE'}")
except Exception as e:
    print(f"Error listing directory: {e}")