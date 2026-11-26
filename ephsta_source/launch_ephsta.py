import ctypes
from ctypes import CDLL, c_int
import numpy as np

ephsta = ctypes.CDLL('./ephsta.so')
# Specify the argument and return types
ephsta.Chi2_function_python.argtypes = [ ctypes.POINTER(ctypes.c_double), ctypes.c_char_p]
ephsta.Chi2_function_python.restype = ctypes.c_double

#tab = np.zeros[7]
#tab =np.array([10000., -0.16849,-0.14579 ,41508.32841, 10.81453 ,68.24672 ,
#               2.92260, 0.36414], dtype=np.float64)
tab =np.array([1.00000000e+04, 0.2150, 0.4448,  1342.578233,
  10.323804,  64.201125,  2.251058,  0.219226])
c_array = tab.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
config_str = b"config_file1_s_2_1"

print(ephsta.Chi2_function_python(c_array,config_str))

chi2 =ephsta.Chi2_function_python(c_array,config_str)

print("finished with chi2")
'''

ephsta.Residuals_python.argtypes = [ ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),ctypes.c_char_p, ctypes.c_int]
ephsta.Residuals_python.restype = ctypes.c_void_p
w = 25
res = np.zeros(w*w)
res_array = res.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
model = np.zeros(w*w)
model_array = res.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
ephsta.Residuals_python(c_array,res_array,model_array,config_str,w)
#for i in range(0,w*w):
#   print(res_array[i],i)
gain = 3.2

def residuals(tab):
    config_str = b"config_file1_s_2_1"
    w = 25
    model = np.zeros(w*w)
    res = np.zeros(w*w)
    c_array = tab.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    res_array = res.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    model_array = res.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ephsta.Residuals_python.argtypes = [ ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),ctypes.c_char_p]
    ephsta.Residuals_python.restype = ctypes.c_void_p
    ephsta.Residuals_python(c_array,res_array,model_array,config_str)
    for i in range(0,w*w):
        res[i] = res_array[i]
    #res_array = np.array(res_array, dtype=np.float64)
    
    return res;
    
res = residuals(tab)

from astropy.io import fits

image = "1_sub_sub_event.fits"
with fits.open(image) as hdu:
 
        science_data = hdu[0].data
        science_header = hdu[0].header
 #cgx, cgy, total flux, sky,theta, distance and total flux ratio

y_err = np.zeros(len(science_data))
y_err =science_data/gain
from scipy.optimize import least_squares

result = least_squares(
    residuals,
    tab,
    #args=(),
    #bounds=(lower_bounds, upper_bounds),
    method='lm',  # Trust Region Reflective; alternatives: 'lm' (Levenberg-Marquardt), 'dogbox'
)



fitted_params = result.x
residual_vector = result.fun
chi2 = np.sum(residual_vector**2)
dof = w*w - len(fitted_params)
reduced_chi2 = chi2 / dof

print("Fitted parameters:", fitted_params)
print("Chi-squared:", chi2)
print("Reduced chi-squared:", reduced_chi2)
print("Success:", result.success)
print("Message:", result.message)
'''
