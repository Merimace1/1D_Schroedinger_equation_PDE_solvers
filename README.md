# Computational Physics Exercise Sheet 1

This repository contains solutions to the first exercise sheet from the course "Methods of Computational Physics" (WiSe 2024/25) at the University of Göttingen.

The exercises involve numerical solutions to the Schrödinger equation for various potentials, including finite wells and sinusoidal potentials, using finite difference methods and numerical integration techniques.

## Features

- Numerical computation of bound states for potential wells
- Energy spectrum analysis
- Wave function visualization
- Comparison of numerical methods (Euler, Crank-Nicolson, etc.)
- Error analysis and scaling studies

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/computational-physics-sheet1.git
   cd computational-physics-sheet1
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

The Python files (`methods11.py` to `methods14.py`) contain implementations for different exercises. Each file includes functions that can be imported and used.

To run the implementations:
- Open the respective `.py` file
- Uncomment the code sections marked between the implementation headers
- Run the file: `python methods11.py`

The `visualize.py` script provides plotting utilities for the results.

Example data and figures are stored in `data_figures/`.

## Project Structure

- `methods11.py`: Bound states for potential wells
- `methods12.py`: Energy spectra and wave functions
- `methods13.py`: Additional exercises
- `methods14.py`: Numerical integration methods
- `visualize.py`: Plotting functions
- `data_figures/`: Generated data and figures
- `requirements.txt`: Python dependencies

## Dependencies

- numpy
- scipy
- matplotlib

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Feel free to open issues or submit pull requests for improvements.

