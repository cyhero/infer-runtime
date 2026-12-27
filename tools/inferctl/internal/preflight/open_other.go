//go:build !unix

package preflight

import "os"

func openNonBlocking(path string) (*os.File, error) { return os.Open(path) }
