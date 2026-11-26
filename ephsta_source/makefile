# Detect operating system
UNAME := $(shell uname)

# Compiler
CC = gcc

# Compiler flags
CFLAGS = -Wall -fPIC -fcommon

# Linker flags
LDFLAGS = -lm

# Shared library flags
SHARED_FLAGS = -shared

# Source files
SRCS = readfits.c writefits.c Image_reconstruction.c \
       Gravitation_center.c amoeba.c amotry.c Spline_functions.c \
       python_functions.c

EXEC_SRCS = main.c

# Object files
OBJS = $(SRCS:.c=.o)

# Targets
EXEC = ephsta
LIB = libephsta.so

# Default target builds both
all: $(EXEC) $(LIB)

# Executable
$(EXEC): $(OBJS) $(EXEC_SRCS:.c=.o)
	$(CC) -o $@ $^ $(LDFLAGS)

# Shared library (for ctypes / Jupyter)
$(LIB): $(OBJS)
	$(CC) $(SHARED_FLAGS) -o $@ $^ $(LDFLAGS)

# Compile objects
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Clean
clean:
	rm -f $(OBJS) $(EXEC) $(LIB)
