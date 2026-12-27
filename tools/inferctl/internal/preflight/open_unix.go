//go:build unix

package preflight

import (
	"os"
	"syscall"
)

// openNonBlocking opens path without blocking on FIFOs (a FIFO with no writer
// would otherwise hang the scanner forever). Symlinks are followed.
func openNonBlocking(path string) (*os.File, error) {
	fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_NONBLOCK|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(fd), path), nil
}
