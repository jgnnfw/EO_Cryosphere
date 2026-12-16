# Analysis of a Glacier in Nepal

In this project, we analyze an unnamed glacier in Nepal (30°12′43.6′′ N, 81°46′30.4′′ E). 
We analyze the following aspects:
- Area
- Surface temperature
- Surface wetness

## Coding

Most of the code was developed in notebooks (`old notebooks`). 
It was then combined into one notebook `main.ipynb`, with the code living in separate Python files:

| aspect                   | file                                                           | 
|--------------------------|----------------------------------------------------------------| 
| glacier area             | `glacier_area.py`                                              |
| surface temperature      | `gst_line.py` <br> (unused for final argument: `gst_pixel.py`) |
| surface wetness          | `sar_snow.py`                                                  |
| plotting with matplotlib | `plotting.py`                                                  |
| other functions          | `io_param_functions.py`                                        |

## Report

The report was written in LaTeX with overleaf. It can be compiled using pdflatex on `main.tex`.