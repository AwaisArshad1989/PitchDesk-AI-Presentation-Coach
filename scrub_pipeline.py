import os
import re

def scrub_file(filepath):
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Replace common non-ASCII characters seen in the logs
        # Emojis and decorative lines
        new_content = content.replace("──", "--").replace("—", "-").replace("✨", "").replace("✅", "[OK]").replace("❌", "[FAIL]")
        
        # Regex to catch any remaining non-ASCII
        # replace any non-ascii character with its closest equivalent if possible, or just remove it
        new_content = re.sub(r'[^\x00-\x7f]', '', new_content)

        if content != new_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(new_content)
            return True
        return False
    except Exception as e:
        print(f"Error scrubbing {filepath}: {e}")
        return False

pipeline_dir = r"c:\Users\muham\OneDrive\Desktop\pitch\pitch\pipeline"
for root, dirs, files in os.walk(pipeline_dir):
    for file in files:
        if file.endswith(".py"):
            path = os.path.join(root, file)
            if scrub_file(path):
                print(f"Scrubbed: {path}")
