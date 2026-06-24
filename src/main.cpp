#include "ofMain.h"
#include "ofApp.h"

int main(int argc, char** argv) {
	std::string directoryPath;
	if(argc >= 2) {
		directoryPath = argv[1];
	} else {
		directoryPath = "/Users/momoha/Library/Mobile Documents/com~apple~CloudDocs/Documents/master/gadget4-dm";
	}

	ofGLFWWindowSettings settings;
	settings.setGLVersion(3, 2);
//	settings.setSize(3840, 2160);
	settings.setSize(7680, 4320);
	settings.monitor = 1;
	settings.windowMode = OF_FULLSCREEN;

	auto window = ofCreateWindow(settings);
	ofRunApp(window, std::make_shared<ofApp>(directoryPath));
	ofRunMainLoop();
}


