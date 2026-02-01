from setuptools import find_packages, setup

setup(
    name='credit_default_prediction',
    packages=find_packages(),
    version='0.1.0',
    description='Automated ML pipeline for credit default prediction (PD-model)',
    author='Your Name',
    license='MIT',
    install_requires=[
        'numpy',
        'pandas',
        'scikit-learn==1.8.0',
        'mlflow',
        'great-expectations',
        'dvc',
        'fastapi',
        'uvicorn',
        'prometheus-client',
        'xlrd',
    ],
)
