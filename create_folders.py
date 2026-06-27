import os

print("Creating the required folder structure...")

# The base folder for all our sorted data
base_folder = 'data'

# The subfolders for our training and validation sets
sub_folders = ['train', 'validation']

# The class folders that will go inside 'train' and 'validation'
class_folders = [
    '0_normal', 
    '1_mild', 
    '2_moderate', 
    '3_severe', 
    '4_proliferative'
]

# Loop through 'train' and 'validation'
for sub in sub_folders:
    # Loop through the class names
    for class_name in class_folders:
        # Create the full path (e.g., 'data/train/0_normal')
        folder_path = os.path.join(base_folder, sub, class_name)
        
        # Create the directory. 
        # The 'exist_ok=True' part means it won't cause an error
        # if the folder already exists.
        os.makedirs(folder_path, exist_ok=True)
        print(f"Created folder: {folder_path}")

print("\nFolder structure created successfully!")
