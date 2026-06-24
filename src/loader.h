#pragma once

#include "ofMain.h"

struct ParticleFrame {
	int frameNumber = 0;
	std::string filePath;
	std::vector<glm::vec3> coordinates;
	std::vector<std::uint64_t> particleIds;
};

using ParticleCoordinateSequence = std::vector<std::vector<glm::vec3>>;

class ParticleSequenceLoader {
public:
	std::vector<ParticleFrame> discoverFrames(const std::string& directoryPath) const;
	ParticleFrame loadFrame(const std::string& filePath) const;
	ParticleCoordinateSequence loadCoordinateSequence(const std::string& directoryPath) const;

private:
	int parseFrameNumber(const std::string& fileName) const;
};
