# PUSH FINCON TO YOUR GITHUB REPOSITORY

# After creating your repository on GitHub, run these commands:

# 1. Add your GitHub repository as the remote origin
# Replace "mohammad-eb" with your username and "your-repo-name" with your actual repo name
git remote add origin https://github.com/mohammad-eb/your-repo-name.git

# 2. Verify the remote was added correctly
git remote -v

# 3. Push the code to your GitHub repository
git push -u origin master

# If you get authentication errors, you may need to use a Personal Access Token:
# 1. Generate a token at: https://github.com/settings/tokens
# 2. Use it in the remote URL:
# git remote set-url origin https://your-token@github.com/mohammad-eb/your-repo-name.git
# git push -u origin master

# Alternatively, if you have SSH set up:
# git remote set-url origin git@github.com:mohammad-eb/your-repo-name.git
# git push -u origin master