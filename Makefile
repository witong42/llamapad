PREFIX ?= /usr/local/bin
BIN     = llamapad

.PHONY: build install uninstall clean

build:
	go build -o $(BIN) .

install: build
	sudo install -m 755 $(BIN) $(PREFIX)/$(BIN)

uninstall:
	sudo rm -f $(PREFIX)/$(BIN)

clean:
	rm -f $(BIN)
