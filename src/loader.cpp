#include "loader.h"
#include <H5Cpp.h>
#include <algorithm>
#include <limits>

using namespace H5;

int ParticleSequenceLoader::parseFrameNumber(const std::string& fileName) const {
	const std::string suffix = "-output.hdf5";
	if(fileName.size() <= suffix.size() || fileName.rfind(suffix) != fileName.size() - suffix.size()) {
		return -1;
	}

	const std::string prefix = fileName.substr(0, fileName.size() - suffix.size());
	if(prefix.empty()) {
		return -1;
	}

	for(char c : prefix) {
		if(!std::isdigit(static_cast<unsigned char>(c))) {
			return -1;
		}
	}

	return std::stoi(prefix);
}

std::vector<ParticleFrame> ParticleSequenceLoader::discoverFrames(const std::string& directoryPath) const {
	ofDirectory directory(directoryPath);
	directory.allowExt("hdf5");
	directory.listDir();

	std::vector<ParticleFrame> frames;
	for(const auto& file : directory.getFiles()) {
		const std::string fileName = file.getFileName();
		const int frameNumber = parseFrameNumber(fileName);
		if(frameNumber < 0) {
			continue;
		}

		ParticleFrame frame;
		frame.frameNumber = frameNumber;
		frame.filePath = file.getAbsolutePath();
		frames.push_back(std::move(frame));
	}

	std::sort(frames.begin(), frames.end(), [](const ParticleFrame& a, const ParticleFrame& b) {
		return a.frameNumber < b.frameNumber;
	});

	return frames;
}

ParticleFrame ParticleSequenceLoader::loadFrame(const std::string& filePath) const {
	ParticleFrame frame;
	frame.filePath = filePath;
	frame.frameNumber = parseFrameNumber(ofFilePath::getFileName(filePath));

	H5File file(filePath, H5F_ACC_RDONLY);
	DataSet coordinateSet = file.openDataSet("/PartType1/Coordinates");
	DataSpace coordinateSpace = coordinateSet.getSpace();

	hsize_t dims[2] = {0, 0};
	coordinateSpace.getSimpleExtentDims(dims, nullptr);
	if(dims[1] != 3) {
		throw std::runtime_error("Coordinates dataset must have shape (N, 3)");
	}

	std::vector<float> rawCoordinates(static_cast<std::size_t>(dims[0] * dims[1]));
	coordinateSet.read(rawCoordinates.data(), PredType::NATIVE_FLOAT);

	DataSet particleIdSet = file.openDataSet("/PartType1/ParticleIDs");
	DataSpace particleIdSpace = particleIdSet.getSpace();
	hsize_t idDims[1] = {0};
	particleIdSpace.getSimpleExtentDims(idDims, nullptr);
	if(idDims[0] != dims[0]) {
		throw std::runtime_error("ParticleIDs dataset length must match Coordinates row count");
	}

	frame.particleIds.resize(static_cast<std::size_t>(idDims[0]));
	particleIdSet.read(frame.particleIds.data(), PredType::NATIVE_UINT64);

	frame.coordinates.resize(static_cast<std::size_t>(dims[0]));
	for(std::size_t i = 0; i < frame.coordinates.size(); ++i) {
		frame.coordinates[i] = glm::vec3(
			rawCoordinates[i * 3 + 0],
			rawCoordinates[i * 3 + 1],
			rawCoordinates[i * 3 + 2]
		);
	}

	std::vector<std::size_t> order(frame.particleIds.size());
	for(std::size_t i = 0; i < order.size(); ++i) {
		order[i] = i;
	}

	std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
		return frame.particleIds[a] < frame.particleIds[b];
	});

	std::vector<std::uint64_t> sortedIds(order.size());
	std::vector<glm::vec3> sortedCoordinates(order.size());
	for(std::size_t i = 0; i < order.size(); ++i) {
		sortedIds[i] = frame.particleIds[order[i]];
		sortedCoordinates[i] = frame.coordinates[order[i]];
	}
	frame.particleIds = std::move(sortedIds);
	frame.coordinates = std::move(sortedCoordinates);

	return frame;
}

ParticleCoordinateSequence ParticleSequenceLoader::loadCoordinateSequence(const std::string& directoryPath) const {
	const std::vector<ParticleFrame> frames = discoverFrames(directoryPath);
	ParticleCoordinateSequence sequence;
	sequence.reserve(frames.size());

	for(const auto& frame : frames) {
		sequence.push_back(loadFrame(frame.filePath).coordinates);
	}

	return sequence;
}
