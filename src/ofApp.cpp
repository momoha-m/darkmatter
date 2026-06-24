#include "ofApp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace {
constexpr std::uint32_t kCacheVersion = 1;
constexpr std::uint32_t kFrameCacheMagic = 0x47344348; // G4CH
float smoothMetric(float previous, float sample, float blend = 0.14f) {
	return previous <= 0.0f ? sample : glm::mix(previous, sample, ofClamp(blend, 0.0f, 1.0f));
}

ofColor colorForParticle(std::size_t index) {
	(void)index;
	return ofColor::white;
}

struct VoxelAccumulator {
	glm::vec3 sum = glm::vec3(0.0f);
	int count = 0;
};

using VoxelKey = std::array<int, 3>;

struct VoxelKeyHash {
	std::size_t operator()(const VoxelKey& key) const {
		std::size_t seed = 0;
		for(int value : key) {
			seed ^= std::hash<int>{}(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
		}
		return seed;
	}
};

std::uint64_t fnv1aAppend(std::uint64_t seed, const void* data, std::size_t size) {
	const auto* bytes = static_cast<const std::uint8_t*>(data);
	for(std::size_t i = 0; i < size; ++i) {
		seed ^= static_cast<std::uint64_t>(bytes[i]);
		seed *= 1099511628211ull;
	}
	return seed;
}

template <typename T>
std::uint64_t fnv1aValue(std::uint64_t seed, const T& value) {
	return fnv1aAppend(seed, &value, sizeof(T));
}

void writeVec3Triples(std::ofstream& output, const std::vector<glm::vec3>& values) {
	for(const auto& value : values) {
		const float triple[3] = {value.x, value.y, value.z};
		output.write(reinterpret_cast<const char*>(triple), sizeof(triple));
	}
}

bool readVec3Triples(std::ifstream& input, std::vector<glm::vec3>& values, std::size_t count) {
	values.resize(count);
	for(std::size_t i = 0; i < count; ++i) {
		float triple[3] = {0.0f, 0.0f, 0.0f};
		input.read(reinterpret_cast<char*>(triple), sizeof(triple));
		if(!input) {
			return false;
		}
		values[i] = glm::vec3(triple[0], triple[1], triple[2]);
	}
	return true;
}
}

ofApp::ofApp(std::string directoryPath)
: directoryPath(std::move(directoryPath)) {
}

void ofApp::setup() {
	ofSetWindowTitle("gadget4 PTSM");
	ofSetFrameRate(60);
	ofSetVerticalSync(true);
	ofBackground(0);
	ofEnableDepthTest();
	ofDisableArbTex();
	glEnable(GL_PROGRAM_POINT_SIZE);

	guiParams.setName("gadget4 PTSM");
	guiParams.add(sigmaParam.set("sigma", sigma, 0.08f, 0.45f));
	guiParams.add(kineticParam.set("kinetic", initialKineticEnergy, 0.001f, 0.120f));
	guiParams.add(retentionParam.set("retention", energyRetention, 0.900f, 1.000f));
	guiParams.add(dtParam.set("dt", dt, 0.0005f, 0.050f));
	guiParams.add(particleRadiusParam.set("particleSize", particleRadius, 0.003f, 0.05f));
	guiParams.add(trailAlphaParam.set("trailAlpha", trailAlpha, 0.0f, 255.0f));
	guiParams.add(particleCountParam.set("particles", particleCount, 1, 24));
	guiParams.add(trailLengthParam.set("trail", trailLength, 200, 30000));
	guiParams.add(substepsParam.set("substeps", simulationSubsteps, 1, 12));
	guiParams.add(trailSmoothingParam.set("smooth", trailSmoothingSize, 0, 20));
	guiParams.add(pointCloudSizeParam.set("pointSize", 4.0f, 1.0f, 6.0f));
	guiParams.add(pointCloudFullResParam.set("cloudFull", pointCloudFullResolution));
	guiParams.add(pointCloudDisplayCountParam.set("cloudDraw", 100000, 1000, 300000));
	guiParams.add(attractorsParam.set("attractors", showAttractors));
	guiParams.add(pointCloudParam.set("pointCloud", showPointCloud));
	guiParams.add(showChaseLeadParam.set("showChaseLead", showChaseLeadParticle));
	guiParams.add(guiVisibleParam.set("gui", showGui));
	gui.setup(guiParams);
	gui.setPosition(20, 20);

	oscSender.setup(oscHost, oscPort);

	frameFiles = sequenceLoader.discoverFrames(directoryPath);
	if(frameFiles.empty()) {
		ofLogError() << "No *-output.hdf5 files found in " << directoryPath;
		return;
	}

	lastPointCloudDisplayCount = pointCloudDisplayCountParam;

	const std::string vertexShader = R"(
		#version 150

		uniform mat4 modelViewMatrix;
		uniform mat4 projectionMatrix;
		uniform sampler2D positionTexture;
		uniform sampler2D nextPositionTexture;
		uniform int textureWidth;
		uniform int displayStride;
		uniform float pointSize;
		uniform float frameBlend;
		uniform float periodicExtent;
		uniform vec3 worldCenter;
		in vec4 position;

		void main() {
			int particleIndex = gl_VertexID * displayStride;
			int x = particleIndex % textureWidth;
			int y = particleIndex / textureWidth;
			vec3 coord = texelFetch(positionTexture, ivec2(x, y), 0).rgb;
			vec3 nextCoord = texelFetch(nextPositionTexture, ivec2(x, y), 0).rgb;
			if(periodicExtent > 0.0) {
				vec3 delta = nextCoord - coord;
				delta -= round(delta / periodicExtent) * periodicExtent;
				coord += delta * frameBlend;
			} else {
				coord = mix(coord, nextCoord, frameBlend);
			}
			vec3 world = coord - worldCenter;
			gl_Position = projectionMatrix * modelViewMatrix * vec4(world, 1.0);
			gl_PointSize = max(pointSize, 2.2);
		}
	)";

	const std::string fragmentShader = R"(
		#version 150

		out vec4 fragColor;

		void main() {
			vec2 centered = gl_PointCoord * 2.0 - 1.0;
			float radius2 = dot(centered, centered);
			float glow = exp(-radius2 * 2.6);
			vec3 color = vec3(0.22, 0.56, 1.0) * glow;
			fragColor = vec4(color, glow * 0.34);
		}
	)";

	pointShader.setupShaderFromSource(GL_VERTEX_SHADER, vertexShader);
	pointShader.setupShaderFromSource(GL_FRAGMENT_SHADER, fragmentShader);
	pointShader.bindDefaults();
	pointShader.linkProgram();

	cam.setDistance(4.8f);
	cam.setNearClip(0.01f);
	cam.setFarClip(100000.0f);
	cam.setTarget(glm::vec3(0.0f));
	cam.enableMouseInput();

	particleSphere.setRadius(particleRadius);
	particleSphere.setResolution(8);
	attractorSphere.setRadius(sigma);
	attractorSphere.setResolution(10);
	attractorCoreSphere.setRadius(0.03f);
	attractorCoreSphere.setResolution(8);

	if(!preloadAllFrameData()) {
		ofLogError() << "Failed to preload gadget4 frame data from " << directoryPath;
		return;
	}

	syncFrameState();
	resetParticles();
	currentVelocitySquared = computeVelocitySquared();
	lastFrameChangeTime = ofGetElapsedTimef();
	lastUpdateTime = lastFrameChangeTime;
}

void ofApp::update() {
	const auto updateStart = std::chrono::steady_clock::now();
	if(frameFiles.empty()) {
		return;
	}

	finishNextFramePrefetch();
	syncGuiToSimulation();

	const float now = ofGetElapsedTimef();
	const double deltaSeconds = std::max(0.0f, now - lastUpdateTime);
	const double previousPlaybackPosition = playbackFramePosition;
	updatePlaybackPosition(deltaSeconds);
	lastUpdateTime = now;

	if(framePlaybackEnabled) {
		applyPlaybackPosition(true);
		lastFrameChangeTime = now - currentFrameBlend * frameInterval;
	}

	currentVelocitySquared = computeVelocitySquared();
	if(!simulationPaused) {
		const auto simulationStart = std::chrono::steady_clock::now();
		for(int step = 0; step < simulationSubsteps; ++step) {
			double substepPlaybackPosition = playbackFramePosition;
			if(framePlaybackEnabled && simulationSubsteps > 0) {
				const double alpha = (static_cast<double>(step) + 1.0) / static_cast<double>(simulationSubsteps);
				substepPlaybackPosition = previousPlaybackPosition + (playbackFramePosition - previousPlaybackPosition) * alpha;
			}
			std::size_t simFrameIndex = currentFrameIndex;
			float simFrameBlend = currentFrameBlend;
			frameStateForPosition(substepPlaybackPosition, simFrameIndex, simFrameBlend);
			stepSimulation(simFrameIndex, simFrameBlend);
		}
		const auto simulationEnd = std::chrono::steady_clock::now();
		const float simulationMs = std::chrono::duration<float, std::milli>(simulationEnd - simulationStart).count();
		simulationTimeMsSmoothed = smoothMetric(simulationTimeMsSmoothed, simulationMs);
		currentVelocitySquared = computeVelocitySquared();
	} else {
		simulationTimeMsSmoothed = smoothMetric(simulationTimeMsSmoothed, 0.0f);
	}
	updateDisplayedParticles(deltaSeconds);

	sendVelocitySquaredOsc(currentVelocitySquared);
	sendOscMetrics(buildOscMetrics());
	for(auto& particle : particles) {
		particle.attractorChanged = false;
	}
	updateCameraFromParticle();

	const auto updateEnd = std::chrono::steady_clock::now();
	const float updateMs = std::chrono::duration<float, std::milli>(updateEnd - updateStart).count();
	updateTimeMsSmoothed = smoothMetric(updateTimeMsSmoothed, updateMs);
	const float frameTimeMs = ofGetLastFrameTime() * 1000.0f;
	frameTimeMsSmoothed = smoothMetric(frameTimeMsSmoothed, frameTimeMs);
	const float fps = frameTimeMs > std::numeric_limits<float>::epsilon() ? 1000.0f / frameTimeMs : 0.0f;
	fpsSmoothed = smoothMetric(fpsSmoothed, fps);
}

void ofApp::draw() {
	const auto drawStart = std::chrono::steady_clock::now();
	ofBackground(0);

	if(!frameTexture.isAllocated()) {
		ofDrawBitmapStringHighlight("No frame loaded", 20, 20);
		return;
	}

	cam.begin();

	ofPushStyle();
	ofNoFill();
	ofSetColor(255, 48);
	const glm::vec3 worldCenter = 0.5f * (worldMin + worldMax);
	const glm::vec3 worldSize = worldMax - worldMin;
	ofDrawBox(worldCenter, worldSize.x, worldSize.y, worldSize.z);
	ofPopStyle();

	if(showPointCloud && currentDisplayParticleCount > 0) {
		glEnable(GL_BLEND);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE);
		glDepthMask(GL_FALSE);
		pointShader.begin();
		pointShader.setUniformTexture("positionTexture", frameTexture, 0);
		pointShader.setUniformTexture(
			"nextPositionTexture",
			nextFrameTexture.isAllocated() ? nextFrameTexture : frameTexture,
			1
		);
		pointShader.setUniform1i("textureWidth", textureWidth);
		pointShader.setUniform1i("displayStride", static_cast<int>(displayStride));
		pointShader.setUniform1f("pointSize", pointCloudSizeParam);
		pointShader.setUniform1f("frameBlend", getRenderBlend());
		pointShader.setUniform1f("periodicExtent", pointCloudPeriodicExtent);
		pointShader.setUniform3f("worldCenter", sequenceCenter);
		pointShader.setUniformMatrix4f("modelViewMatrix", cam.getModelViewMatrix());
		pointShader.setUniformMatrix4f("projectionMatrix", cam.getProjectionMatrix());
		drawMesh.draw();
		pointShader.end();
		glDepthMask(GL_TRUE);
		glDisable(GL_BLEND);
	}

	for(std::size_t i = 0; i < particles.size(); ++i) {
		auto& particle = particles[i];
		const bool hideLeadParticle =
			i == 0 && (cameraMode == 1 || (cameraMode == 2 && !showChaseLeadParticle));
		if(hideLeadParticle) {
			continue;
		}

		if(particle.trail.size() >= 2) {
			if(particle.trailDirty) {
				rebuildParticleTrailCache(particle);
			}
			const ofPolyline& drawLine =
				particle.cachedSmoothedTrail.size() >= 2 ? particle.cachedSmoothedTrail : particle.cachedTrail;

			ofPushStyle();
			ofNoFill();
			ofEnableBlendMode(OF_BLENDMODE_ALPHA);
			ofSetColor(particle.color.r, particle.color.g, particle.color.b, static_cast<int>(trailAlpha));
			ofSetLineWidth(1.1f);
			drawLine.draw();
			ofDisableBlendMode();
			ofPopStyle();
		}

		ofPushStyle();
		ofSetColor(particle.color);
		ofPushMatrix();
		ofTranslate(particle.displayPosition);
		particleSphere.draw();
		ofPopMatrix();
		ofPopStyle();
	}

	if(showAttractors && currentFrameIndex < frameAttractors.size()) {
		ofPushStyle();
		ofNoFill();
		ofSetColor(255, 36);
		for(const auto& attractor : frameAttractors[currentFrameIndex]) {
			ofPushMatrix();
			ofTranslate(attractor);
			attractorSphere.drawWireframe();
			ofSetColor(255, 180);
			attractorCoreSphere.draw();
			ofPopMatrix();
			ofSetColor(255, 36);
		}
		ofPopStyle();
	}

	cam.end();

	if(showGui) {
		ofDisableDepthTest();
		ofSetColor(255);
		gui.draw();
		ofEnableDepthTest();
	}

	const auto& frame = frameFiles[currentFrameIndex];
	ofDrawBitmapStringHighlight(
		"frame: " + ofToString(frame.frameNumber) +
		"\nparticles: " + ofToString(currentParticleCount) +
		"\ndisplayed: " + ofToString(currentDisplayParticleCount) +
		"\nattractors: " + ofToString(frameAttractors[currentFrameIndex].size()) +
		"\nv^2: " + ofToString(currentVelocitySquared, 8) +
		"\nfps: " + ofToString(fpsSmoothed, 1) +
		"\nframe ms: " + ofToString(frameTimeMsSmoothed, 2) +
		"\nupdate ms: " + ofToString(updateTimeMsSmoothed, 2) +
		"\nsim ms: " + ofToString(simulationTimeMsSmoothed, 2) +
		"\ndraw ms: " + ofToString(drawTimeMsSmoothed, 2),
		20, 20
	);
//	ofDrawBitmapStringHighlight(
//		"frame: " + ofToString(frame.frameNumber) +
//		"\nparticles: " + ofToString(currentParticleCount) +
//		"\ndisplayed: " + ofToString(currentDisplayParticleCount) +
//		"\nattractors: " + ofToString(frameAttractors[currentFrameIndex].size()) +
//		"\nv^2: " + ofToString(currentVelocitySquared, 8) +
//		"\ncamera: " + cameraModeLabel() +
//		"\nspace: pause sim+playback  left/right: frame  p: respawn particles  a: attractors  g: gui  c: camera",
//		20, 20
//	);
	const auto drawEnd = std::chrono::steady_clock::now();
	const float drawMs = std::chrono::duration<float, std::milli>(drawEnd - drawStart).count();
	drawTimeMsSmoothed = smoothMetric(drawTimeMsSmoothed, drawMs);
}

void ofApp::exit() {
	sendVelocitySquaredOsc(currentVelocitySquared);
	sendOscMetrics(buildOscMetrics());
}

void ofApp::keyPressed(int key) {
	if(frameFiles.empty()) {
		return;
	}

	if(key == ' ') {
		simulationPaused = !simulationPaused;
		framePlaybackEnabled = !framePlaybackEnabled;
		lastUpdateTime = ofGetElapsedTimef();
		lastFrameChangeTime = lastUpdateTime - currentFrameBlend * frameInterval;
	} else if(key == 'r' || key == 'p') {
		resetParticles();
	} else if(key == 'a') {
		showAttractors = !showAttractors;
		attractorsParam = showAttractors;
	} else if(key == 'g') {
		showGui = !showGui;
		guiVisibleParam = showGui;
	} else if(key == 'c') {
		cameraMode = (cameraMode + 1) % 3;
		if(cameraMode == 0) {
			cam.enableMouseInput();
			cam.setTarget(glm::vec3(0.0f));
			cam.setDistance(4.8f);
			cameraStateInitialized = false;
		} else {
			cam.disableMouseInput();
			cameraStateInitialized = false;
			updateCameraFromParticle();
		}
	} else if(key == OF_KEY_RIGHT) {
		playbackFramePosition = std::floor(playbackFramePosition) + 1.0;
		applyPlaybackPosition(true);
		syncFrameState();
	} else if(key == OF_KEY_LEFT) {
		playbackFramePosition = std::floor(playbackFramePosition) - 1.0;
		applyPlaybackPosition(true);
		syncFrameState();
	}
}

void ofApp::windowResized(int w, int h) {
	(void)w;
	(void)h;
	gui.setPosition(20, 20);
}

bool ofApp::preloadAllFrameData() {
	if(frameFiles.empty()) {
		return false;
	}

	cacheDirectory = buildCacheDirectory();
	if(loadPreprocessedCache(cacheDirectory)) {
		return true;
	}

	frameParticleCounts.clear();
	frameAttractors.clear();
	frameParticleCounts.resize(frameFiles.size(), 0);
	frameAttractors.resize(frameFiles.size());
	frameTexture.clear();
	nextFrameTexture.clear();
	loadedRenderFrameIndex = std::numeric_limits<std::size_t>::max();
	loadedNextRenderFrameIndex = std::numeric_limits<std::size_t>::max();

	maxParticleCount = 0;
	std::vector<ParticleFrame> loadedFrames(frameFiles.size());
	glm::vec3 rawMin(std::numeric_limits<float>::max());
	glm::vec3 rawMax(std::numeric_limits<float>::lowest());

	for(std::size_t frameIndex = 0; frameIndex < frameFiles.size(); ++frameIndex) {
		loadedFrames[frameIndex] = sequenceLoader.loadFrame(frameFiles[frameIndex].filePath);
		const ParticleFrame& frame = loadedFrames[frameIndex];
		const std::size_t particleCount = frame.coordinates.size();
		if(particleCount == 0) {
			ofLogWarning() << "Skipping empty frame: " << frameFiles[frameIndex].filePath;
			continue;
		}

		maxParticleCount = std::max(maxParticleCount, particleCount);

		for(const auto& coord : frame.coordinates) {
			rawMin = glm::min(rawMin, coord);
			rawMax = glm::max(rawMax, coord);
		}
	}

	if(maxParticleCount == 0) {
		return false;
	}

	textureWidth = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(maxParticleCount))));
	textureHeight = static_cast<int>((maxParticleCount + static_cast<std::size_t>(textureWidth) - 1) / static_cast<std::size_t>(textureWidth));

	const glm::vec3 rawCenter = 0.5f * (rawMin + rawMax);
	const glm::vec3 rawSize = rawMax - rawMin;
	const glm::vec3 dstMin(-1.35f, -1.05f, -1.05f);
	const glm::vec3 dstMax(1.35f, 1.05f, 1.05f);
	const glm::vec3 dstCenter = 0.5f * (dstMin + dstMax);
	const glm::vec3 dstSize = dstMax - dstMin;
	const float rawExtent = std::max(rawSize.x, std::max(rawSize.y, rawSize.z));
	const float dstExtent = std::min(dstSize.x, std::min(dstSize.y, dstSize.z)) * 0.82f;
	const float scale = rawExtent > std::numeric_limits<float>::epsilon() ? dstExtent / rawExtent : 1.0f;
	worldMin = dstMin;
	worldMax = dstMax;
	sequenceCenter = dstCenter;
	pointCloudPeriodicExtent = dstExtent;

	for(std::size_t frameIndex = 0; frameIndex < frameFiles.size(); ++frameIndex) {
		const ParticleFrame& frame = loadedFrames[frameIndex];
		const std::size_t particleCount = frame.coordinates.size();
		if(particleCount == 0) {
			continue;
		}

		std::vector<glm::vec3> transformed;
		transformed.reserve(frame.coordinates.size());

		for(std::size_t i = 0; i < particleCount; ++i) {
			const glm::vec3 normalized = (frame.coordinates[i] - rawCenter) * scale + dstCenter;
			transformed.push_back(normalized);
		}

		frameAttractors[frameIndex] = compressFrameAttractors(transformed);
		frameParticleCounts[frameIndex] = particleCount;
	}

	rebuildDrawMesh(maxParticleCount);
	if(!writePreprocessedCache(cacheDirectory, loadedFrames, rawMin, rawMax, maxParticleCount)) {
		return false;
	}
	return loadRenderFrame(currentFrameIndex);
}

void ofApp::rebuildDrawMesh(std::size_t particleCount) {
	drawMesh.clear();
	drawMesh.setMode(OF_PRIMITIVE_POINTS);
	drawMesh.getVertices().resize(particleCount, glm::vec3(0.0f));
}

std::vector<glm::vec3> ofApp::compressFrameAttractors(const std::vector<glm::vec3>& points) const {
	if(static_cast<int>(points.size()) <= maxLoadedAttractors) {
		return points;
	}

	glm::vec3 srcMin(std::numeric_limits<float>::max());
	glm::vec3 srcMax(std::numeric_limits<float>::lowest());
	for(const auto& point : points) {
		srcMin = glm::min(srcMin, point);
		srcMax = glm::max(srcMax, point);
	}

	const glm::vec3 srcSize = glm::max(srcMax - srcMin, glm::vec3(std::numeric_limits<float>::epsilon()));
	int gridResolution = 8;
	std::vector<glm::vec3> compressed;

	while(true) {
		std::unordered_map<VoxelKey, VoxelAccumulator, VoxelKeyHash> voxels;
		voxels.reserve(points.size() / 2);

		for(const auto& point : points) {
			const glm::vec3 normalized = (point - srcMin) / srcSize;
			const VoxelKey key = {
				std::min(gridResolution - 1, std::max(0, static_cast<int>(normalized.x * gridResolution))),
				std::min(gridResolution - 1, std::max(0, static_cast<int>(normalized.y * gridResolution))),
				std::min(gridResolution - 1, std::max(0, static_cast<int>(normalized.z * gridResolution)))
			};
			auto& voxel = voxels[key];
			voxel.sum += point;
			++voxel.count;
		}

		compressed.clear();
		compressed.reserve(voxels.size());
		for(const auto& entry : voxels) {
			const VoxelAccumulator& voxel = entry.second;
			compressed.push_back(voxel.sum / static_cast<float>(voxel.count));
		}

		if(static_cast<int>(compressed.size()) <= maxLoadedAttractors || gridResolution <= 2) {
			break;
		}
		gridResolution = std::max(2, gridResolution - 1);
	}

	return compressed;
}

std::filesystem::path ofApp::buildCacheDirectory() const {
	std::uint64_t signature = 1469598103934665603ull;
	signature = fnv1aAppend(signature, directoryPath.data(), directoryPath.size());

	for(const auto& frame : frameFiles) {
		signature = fnv1aValue(signature, static_cast<std::uint64_t>(frame.frameNumber));
		signature = fnv1aAppend(signature, frame.filePath.data(), frame.filePath.size());

		const std::filesystem::path framePath(frame.filePath);
		std::error_code ec;
		if(std::filesystem::exists(framePath, ec)) {
			const auto size = std::filesystem::file_size(framePath, ec);
			if(!ec) {
				signature = fnv1aValue(signature, static_cast<std::uint64_t>(size));
			}

			const auto writeTime = std::filesystem::last_write_time(framePath, ec);
			if(!ec) {
				const auto ticks = writeTime.time_since_epoch().count();
				signature = fnv1aValue(signature, static_cast<std::int64_t>(ticks));
			}
		}
	}

	std::ostringstream name;
	name << "dataset-" << std::hex << std::setw(16) << std::setfill('0') << signature;
	return std::filesystem::path(ofToDataPath("gadget4-cache", true)) / name.str();
}

bool ofApp::loadPreprocessedCache(const std::filesystem::path& cacheDir) {
	const std::filesystem::path manifestPath = cacheDir / "manifest.txt";
	if(!std::filesystem::exists(manifestPath)) {
		return false;
	}

	std::ifstream manifest(manifestPath);
	if(!manifest.is_open()) {
		return false;
	}

	std::uint32_t version = 0;
	std::size_t manifestFrameCount = 0;
	std::size_t maxParticleCount = 0;
	manifest >> version;
	manifest >> manifestFrameCount;
	manifest >> textureWidth >> textureHeight;
	manifest >> worldMin.x >> worldMin.y >> worldMin.z;
	manifest >> worldMax.x >> worldMax.y >> worldMax.z;
	manifest >> sequenceCenter.x >> sequenceCenter.y >> sequenceCenter.z;
	manifest >> maxParticleCount;
	if(!manifest || version != kCacheVersion || manifestFrameCount != frameFiles.size()) {
		return false;
	}
	const glm::vec3 worldSize = worldMax - worldMin;
	pointCloudPeriodicExtent = std::min(worldSize.x, std::min(worldSize.y, worldSize.z)) * 0.82f;

	frameParticleCounts.clear();
	frameAttractors.clear();
	frameParticleCounts.resize(frameFiles.size(), 0);
	frameAttractors.resize(frameFiles.size());
	frameTexture.clear();
	nextFrameTexture.clear();
	loadedRenderFrameIndex = std::numeric_limits<std::size_t>::max();
	loadedNextRenderFrameIndex = std::numeric_limits<std::size_t>::max();

	for(std::size_t frameIndex = 0; frameIndex < frameFiles.size(); ++frameIndex) {
		std::size_t particleCount = 0;
		std::vector<glm::vec3> attractors;
		if(!loadCachedFrameData(frameIndex, particleCount, nullptr, &attractors)) {
			return false;
		}

		frameAttractors[frameIndex] = std::move(attractors);
		frameParticleCounts[frameIndex] = particleCount;
	}

	rebuildDrawMesh(maxParticleCount);
	ofLogNotice() << "Loaded gadget4 cache from " << cacheDir;
	return loadRenderFrame(currentFrameIndex);
}

bool ofApp::loadCachedFrameData(
	std::size_t frameIndex,
	std::size_t& particleCount,
	std::vector<glm::vec3>* positions,
	std::vector<glm::vec3>* attractors
) const {
	if(frameIndex >= frameFiles.size()) {
		return false;
	}

	const std::filesystem::path frameCachePath =
		cacheDirectory / ("frame-" + ofToString(frameFiles[frameIndex].frameNumber) + ".bin");
	std::ifstream input(frameCachePath, std::ios::binary);
	if(!input.is_open()) {
		return false;
	}

	std::uint32_t magic = 0;
	std::uint32_t cachedParticleCount = 0;
	std::uint32_t attractorCount = 0;
	input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
	input.read(reinterpret_cast<char*>(&cachedParticleCount), sizeof(cachedParticleCount));
	input.read(reinterpret_cast<char*>(&attractorCount), sizeof(attractorCount));
	if(!input || magic != kFrameCacheMagic) {
		return false;
	}

	particleCount = static_cast<std::size_t>(cachedParticleCount);
	if(positions != nullptr) {
		if(!readVec3Triples(input, *positions, particleCount)) {
			return false;
		}
	} else {
		const std::streamoff bytesToSkip = static_cast<std::streamoff>(particleCount * 3 * sizeof(float));
		input.seekg(bytesToSkip, std::ios::cur);
		if(!input) {
			return false;
		}
	}

	if(attractors != nullptr) {
		if(!readVec3Triples(input, *attractors, static_cast<std::size_t>(attractorCount))) {
			return false;
		}
	}

	return true;
}

bool ofApp::writePreprocessedCache(
	const std::filesystem::path& cacheDir,
	const std::vector<ParticleFrame>& loadedFrames,
	const glm::vec3& rawMin,
	const glm::vec3& rawMax,
	std::size_t maxParticleCount
) const {
	if(loadedFrames.size() != frameFiles.size()) {
		return false;
	}

	std::error_code ec;
	std::filesystem::create_directories(cacheDir, ec);
	if(ec) {
		ofLogWarning() << "Failed to create cache directory: " << cacheDir;
		return false;
	}

	const glm::vec3 rawCenter = 0.5f * (rawMin + rawMax);
	const glm::vec3 rawSize = rawMax - rawMin;
	const glm::vec3 dstCenter = sequenceCenter;
	const glm::vec3 dstSize = worldMax - worldMin;
	const float rawExtent = std::max(rawSize.x, std::max(rawSize.y, rawSize.z));
	const float dstExtent = std::min(dstSize.x, std::min(dstSize.y, dstSize.z)) * 0.82f;
	const float scale = rawExtent > std::numeric_limits<float>::epsilon() ? dstExtent / rawExtent : 1.0f;

	for(std::size_t frameIndex = 0; frameIndex < loadedFrames.size(); ++frameIndex) {
		const ParticleFrame& frame = loadedFrames[frameIndex];
		const std::filesystem::path frameCachePath =
			cacheDir / ("frame-" + ofToString(frameFiles[frameIndex].frameNumber) + ".bin");
		std::ofstream output(frameCachePath, std::ios::binary);
		if(!output.is_open()) {
			ofLogWarning() << "Failed to open frame cache for writing: " << frameCachePath;
			return false;
		}

		const std::uint32_t magic = kFrameCacheMagic;
		const std::uint32_t particleCount = static_cast<std::uint32_t>(frame.coordinates.size());
		const std::uint32_t attractorCount = static_cast<std::uint32_t>(frameAttractors[frameIndex].size());
		output.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
		output.write(reinterpret_cast<const char*>(&particleCount), sizeof(particleCount));
		output.write(reinterpret_cast<const char*>(&attractorCount), sizeof(attractorCount));

		std::vector<glm::vec3> transformed;
		transformed.reserve(frame.coordinates.size());
		for(const auto& coord : frame.coordinates) {
			transformed.push_back((coord - rawCenter) * scale + dstCenter);
		}

		writeVec3Triples(output, transformed);
		writeVec3Triples(output, frameAttractors[frameIndex]);
		if(!output) {
			ofLogWarning() << "Failed to write frame cache: " << frameCachePath;
			return false;
		}
	}

	const std::filesystem::path manifestPath = cacheDir / "manifest.txt";
	std::ofstream manifest(manifestPath);
	if(!manifest.is_open()) {
		ofLogWarning() << "Failed to write cache manifest: " << manifestPath;
		return false;
	}

	manifest << kCacheVersion << '\n';
	manifest << frameFiles.size() << '\n';
	manifest << textureWidth << ' ' << textureHeight << '\n';
	manifest << worldMin.x << ' ' << worldMin.y << ' ' << worldMin.z << '\n';
	manifest << worldMax.x << ' ' << worldMax.y << ' ' << worldMax.z << '\n';
	manifest << sequenceCenter.x << ' ' << sequenceCenter.y << ' ' << sequenceCenter.z << '\n';
	manifest << maxParticleCount << '\n';
	if(!manifest) {
		ofLogWarning() << "Failed to finalize cache manifest: " << manifestPath;
		return false;
	}

	ofLogNotice() << "Wrote gadget4 cache to " << cacheDir;
	return true;
}

bool ofApp::loadRenderFrame(std::size_t frameIndex) {
	if(frameIndex >= frameFiles.size()) {
		return false;
	}
	if(loadedRenderFrameIndex == frameIndex && frameTexture.isAllocated()) {
		return true;
	}

	std::size_t particleCount = 0;
	std::vector<glm::vec3> positions;
	if(!loadCachedFrameData(frameIndex, particleCount, &positions, nullptr)) {
		return false;
	}

	populateTextureFromPositions(positions);
	loadedRenderFrameIndex = frameIndex;
	return true;
}

bool ofApp::loadNextRenderFrame(std::size_t frameIndex) {
	if(frameIndex >= frameFiles.size()) {
		return false;
	}
	if(loadedNextRenderFrameIndex == frameIndex && nextFrameTexture.isAllocated()) {
		return true;
	}

	std::size_t particleCount = 0;
	std::vector<glm::vec3> positions;
	if(!loadCachedFrameData(frameIndex, particleCount, &positions, nullptr)) {
		return false;
	}

	uploadNextRenderFrame(frameIndex, positions);
	return true;
}

void ofApp::uploadNextRenderFrame(std::size_t frameIndex, const std::vector<glm::vec3>& positions) {
	ofFloatPixels pixels;
	pixels.allocate(textureWidth, textureHeight, 3);
	std::fill(pixels.getData(), pixels.getData() + pixels.size(), 0.0f);

	for(std::size_t i = 0; i < positions.size(); ++i) {
		const std::size_t pixelIndex = i * 3;
		pixels[pixelIndex + 0] = positions[i].x;
		pixels[pixelIndex + 1] = positions[i].y;
		pixels[pixelIndex + 2] = positions[i].z;
	}

	nextFrameTexture.allocate(textureWidth, textureHeight, GL_RGB32F);
	nextFrameTexture.loadData(pixels);
	loadedNextRenderFrameIndex = frameIndex;
}

void ofApp::populateTextureFromPositions(const std::vector<glm::vec3>& positions) {
	ofFloatPixels pixels;
	pixels.allocate(textureWidth, textureHeight, 3);
	std::fill(pixels.getData(), pixels.getData() + pixels.size(), 0.0f);

	for(std::size_t i = 0; i < positions.size(); ++i) {
		const std::size_t pixelIndex = i * 3;
		pixels[pixelIndex + 0] = positions[i].x;
		pixels[pixelIndex + 1] = positions[i].y;
		pixels[pixelIndex + 2] = positions[i].z;
	}

	frameTexture.allocate(textureWidth, textureHeight, GL_RGB32F);
	frameTexture.loadData(pixels);
}

std::size_t ofApp::getDisplayParticleCount(std::size_t particleCount) const {
	if(particleCount == 0) {
		return 0;
	}
	return (particleCount + displayStride - 1) / displayStride;
}

std::size_t ofApp::getInterpolatedParticleCount() const {
	if(frameParticleCounts.empty() || currentFrameIndex >= frameParticleCounts.size()) {
		return 0;
	}
	const std::size_t nextFrameIndex = (currentFrameIndex + 1) % frameFiles.size();
	if(!framePlaybackEnabled || frameFiles.size() < 2 || nextFrameIndex >= frameParticleCounts.size()) {
		return currentParticleCount;
	}
	return std::min(currentParticleCount, frameParticleCounts[nextFrameIndex]);
}

float ofApp::getRenderBlend() const {
	return currentFrameBlend;
}

float ofApp::getSimulationBlend() const {
	return getRenderBlend();
}

void ofApp::updatePlaybackPosition(double deltaSeconds) {
	if(!framePlaybackEnabled || frameFiles.empty() || frameInterval <= std::numeric_limits<float>::epsilon()) {
		return;
	}

	playbackFramePosition += deltaSeconds / static_cast<double>(frameInterval);
	const double frameCount = static_cast<double>(frameFiles.size());
	if(frameCount > 0.0) {
		playbackFramePosition = std::fmod(playbackFramePosition, frameCount);
		if(playbackFramePosition < 0.0) {
			playbackFramePosition += frameCount;
		}
	}
}

void ofApp::frameStateForPosition(double playbackPosition, std::size_t& frameIndex, float& frameBlend) const {
	frameIndex = 0;
	frameBlend = 0.0f;
	if(frameFiles.empty()) {
		return;
	}

	const double frameCount = static_cast<double>(frameFiles.size());
	double wrapped = playbackPosition;
	if(frameCount > 0.0) {
		wrapped = std::fmod(wrapped, frameCount);
		if(wrapped < 0.0) {
			wrapped += frameCount;
		}
	}

	frameIndex = static_cast<std::size_t>(std::floor(wrapped)) % frameFiles.size();
	frameBlend = static_cast<float>(wrapped - std::floor(wrapped));
}

void ofApp::applyPlaybackPosition(bool reloadRenderFrame) {
	std::size_t nextFrameIndex = currentFrameIndex;
	float nextBlend = currentFrameBlend;
	frameStateForPosition(playbackFramePosition, nextFrameIndex, nextBlend);

	const bool frameChanged = nextFrameIndex != currentFrameIndex;
	currentFrameIndex = nextFrameIndex;
	currentFrameBlend = nextBlend;
	if(reloadRenderFrame && (frameChanged || !frameTexture.isAllocated())) {
		syncFrameState();
	}
}

void ofApp::syncFrameState() {
	if(frameParticleCounts.empty() || currentFrameIndex >= frameParticleCounts.size()) {
		currentParticleCount = 0;
		currentDisplayParticleCount = 0;
		return;
	}

	if(currentFrameIndex == loadedNextRenderFrameIndex && nextFrameTexture.isAllocated()) {
		std::swap(frameTexture, nextFrameTexture);
		loadedRenderFrameIndex = currentFrameIndex;
		loadedNextRenderFrameIndex = std::numeric_limits<std::size_t>::max();
		nextFrameTexture.clear();
	}

	if(!loadRenderFrame(currentFrameIndex)) {
		currentParticleCount = 0;
		currentDisplayParticleCount = 0;
		return;
	}
	const std::size_t nextFrameIndex = (currentFrameIndex + 1) % frameFiles.size();
	if(frameFiles.size() > 1) {
		if(loadedNextRenderFrameIndex != nextFrameIndex || !nextFrameTexture.isAllocated()) {
			if(stagedNextFrameData.has_value() && stagedNextFrameData->frameIndex == nextFrameIndex) {
				uploadNextRenderFrame(nextFrameIndex, stagedNextFrameData->positions);
				stagedNextFrameData.reset();
			} else if(!loadNextRenderFrame(nextFrameIndex)) {
				nextFrameTexture.clear();
				loadedNextRenderFrameIndex = std::numeric_limits<std::size_t>::max();
			}
		}
		beginNextFramePrefetch((nextFrameIndex + 1) % frameFiles.size());
	} else {
		nextFrameTexture = frameTexture;
		loadedNextRenderFrameIndex = currentFrameIndex;
	}

	currentParticleCount = frameParticleCounts[currentFrameIndex];
	const std::size_t renderParticleCount = getInterpolatedParticleCount();
	displayStride = 1;
	if(!pointCloudFullResolution) {
		displayStride = std::max<std::size_t>(
			1,
			static_cast<std::size_t>(std::max<std::size_t>(1, renderParticleCount)) /
			static_cast<std::size_t>(std::max(1, pointCloudDisplayCountParam.get()))
		);
	}
	const std::size_t nextDisplayParticleCount = getDisplayParticleCount(renderParticleCount);
	if(nextDisplayParticleCount != currentDisplayParticleCount) {
		currentDisplayParticleCount = nextDisplayParticleCount;
		rebuildDrawMesh(currentDisplayParticleCount);
	}
}

void ofApp::beginNextFramePrefetch(std::size_t frameIndex) {
	if(frameFiles.size() <= 1 || frameIndex >= frameFiles.size()) {
		return;
	}
	if(loadedNextRenderFrameIndex == frameIndex) {
		return;
	}
	if(stagedNextFrameData.has_value() && stagedNextFrameData->frameIndex == frameIndex) {
		return;
	}
	if(nextFramePrefetchFuture.valid()) {
		const auto status = nextFramePrefetchFuture.wait_for(std::chrono::milliseconds(0));
		if(status != std::future_status::ready) {
			return;
		}
		stagedNextFrameData = nextFramePrefetchFuture.get();
		if(stagedNextFrameData.has_value() && stagedNextFrameData->frameIndex == frameIndex) {
			return;
		}
	}

	nextFramePrefetchFuture = std::async(std::launch::async, [this, frameIndex]() {
		PrefetchedFrameData prefetched;
		prefetched.frameIndex = frameIndex;
		std::size_t particleCount = 0;
		if(!loadCachedFrameData(frameIndex, particleCount, &prefetched.positions, nullptr)) {
			prefetched.frameIndex = std::numeric_limits<std::size_t>::max();
			prefetched.positions.clear();
		}
		return prefetched;
	});
}

void ofApp::finishNextFramePrefetch() {
	if(!nextFramePrefetchFuture.valid()) {
		return;
	}
	const auto status = nextFramePrefetchFuture.wait_for(std::chrono::milliseconds(0));
	if(status != std::future_status::ready) {
		return;
	}

	PrefetchedFrameData prefetched = nextFramePrefetchFuture.get();
	if(prefetched.frameIndex == std::numeric_limits<std::size_t>::max() || prefetched.positions.empty()) {
		return;
	}
	stagedNextFrameData = std::move(prefetched);
}

void ofApp::resetParticles() {
	particles.clear();
	particles.reserve(static_cast<std::size_t>(particleCount));

	for(int i = 0; i < particleCount; ++i) {
		SimParticle particle;
		respawnParticle(particle);
		particle.color = colorForParticle(static_cast<std::size_t>(i));
		particles.push_back(std::move(particle));
	}
}

void ofApp::respawnParticle(SimParticle& particle) {
	particle.position = sampleValidSpawnPosition();
	particle.velocity = randomUnitVector() * std::sqrt(2.0f * initialKineticEnergy / particleMass);
	particle.previousAcceleration = glm::vec3(0.0f);
	particle.curvature = 0.0f;
	particle.jerk = 0.0f;
	particle.forceMag = 0.0f;
	particle.speed = glm::length(particle.velocity);
	particle.depth = particle.position.z;
	particle.displayPosition = particle.position;
	particle.displayVelocity = particle.velocity;
	particle.nearestDist = 0.0f;
	particle.attractorId = findNearestAttractorIndex(particle.position, particle.nearestDist);
	particle.attractorChanged = false;
	particle.trail.clear();
	particle.trail.push_back(particle.position);
	particle.trailDirty = true;
	particle.cachedTrail.clear();
	particle.cachedSmoothedTrail.clear();
}

void ofApp::rebuildParticleTrailCache(SimParticle& particle) {
	particle.cachedTrail.clear();
	particle.cachedSmoothedTrail.clear();

	if(particle.trail.empty()) {
		particle.trailDirty = false;
		return;
	}

	const std::size_t stride = std::max<std::size_t>(1, particle.trail.size() / static_cast<std::size_t>(maxTrailDrawPoints));
	std::size_t index = 0;
	for(const auto& point : particle.trail) {
		if(index % stride == 0 || index + 1 == particle.trail.size()) {
			particle.cachedTrail.addVertex(point);
		}
		++index;
	}

	if(trailSmoothingSize > 0 && particle.cachedTrail.size() > static_cast<std::size_t>(trailSmoothingSize + 2)) {
		particle.cachedSmoothedTrail = particle.cachedTrail.getSmoothed(trailSmoothingSize, 0.5f);
	}

	particle.trailDirty = false;
}

void ofApp::updateCameraFromParticle() {
	if(cameraMode == 0 || particles.empty()) {
		return;
	}

	const SimParticle& particle = particles.front();
	const float speedSquared = glm::dot(particle.displayVelocity, particle.displayVelocity);
	if(speedSquared > std::numeric_limits<float>::epsilon()) {
		const glm::vec3 desiredForward = glm::normalize(particle.displayVelocity);
		const float blend = ofClamp(cameraTurnSmoothing, 0.0f, 1.0f);
		cameraForward = glm::normalize(glm::mix(cameraForward, desiredForward, blend));
	}

	const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
	glm::vec3 desiredRight = glm::cross(worldUp, cameraForward);
	if(glm::length2(desiredRight) <= std::numeric_limits<float>::epsilon()) {
		desiredRight = cameraRight;
	} else {
		desiredRight = glm::normalize(desiredRight);
	}

	const float rightBlend = ofClamp(cameraTurnSmoothing * 0.8f, 0.0f, 1.0f);
	cameraRight = glm::normalize(glm::mix(cameraRight, desiredRight, rightBlend));
	const glm::vec3 up = glm::normalize(glm::cross(cameraForward, cameraRight));

	glm::vec3 eyePosition = particle.displayPosition + cameraForward * firstPersonEyeOffset;
	glm::vec3 targetPosition = eyePosition + cameraForward * firstPersonLookAhead;
	if(cameraMode == 2) {
		eyePosition = particle.displayPosition - cameraForward * chaseCameraDistance + up * chaseCameraHeight;
		targetPosition = particle.displayPosition + cameraForward * chaseLookAhead;
	}

	if(!cameraStateInitialized) {
		smoothedCameraPosition = eyePosition;
		smoothedCameraTarget = targetPosition;
		cameraStateInitialized = true;
	} else {
		const float positionBlend = ofClamp(cameraPositionSmoothing, 0.0f, 1.0f);
		const float targetBlend = ofClamp(cameraTargetSmoothing, 0.0f, 1.0f);
		smoothedCameraPosition = glm::mix(smoothedCameraPosition, eyePosition, positionBlend);
		smoothedCameraTarget = glm::mix(smoothedCameraTarget, targetPosition, targetBlend);
	}

	cam.setPosition(smoothedCameraPosition);
	cam.lookAt(smoothedCameraTarget, up);
}

void ofApp::stepSimulation(std::size_t frameIndex, float frameBlend) {
	for(auto& particle : particles) {
		const glm::vec3 force = sampleForce(particle.position, frameIndex, frameBlend);
		particle.velocity = energyRetention * particle.velocity + dt * (force / particleMass);
		particle.position += dt * particle.velocity;

		if(particle.position.x < worldMin.x || particle.position.x > worldMax.x) {
			particle.position.x = ofClamp(particle.position.x, worldMin.x, worldMax.x);
			particle.velocity.x *= -0.92f;
		}
		if(particle.position.y < worldMin.y || particle.position.y > worldMax.y) {
			particle.position.y = ofClamp(particle.position.y, worldMin.y, worldMax.y);
			particle.velocity.y *= -0.92f;
		}
		if(particle.position.z < worldMin.z || particle.position.z > worldMax.z) {
			particle.position.z = ofClamp(particle.position.z, worldMin.z, worldMax.z);
			particle.velocity.z *= -0.92f;
		}

		particle.trail.push_back(particle.position);
		if(static_cast<int>(particle.trail.size()) > trailLength) {
			particle.trail.pop_front();
		}
		particle.trailDirty = true;
		updateParticleMetrics(particle, force);
	}
}

void ofApp::updateParticleMetrics(SimParticle& particle, const glm::vec3& force) {
	particle.forceMag = glm::length(force);
	particle.speed = glm::length(particle.velocity);
	particle.depth = particle.position.z;

	const glm::vec3 acceleration = force / particleMass;
	const float safeDt = std::max(dt, std::numeric_limits<float>::epsilon());
	particle.jerk = glm::length(acceleration - particle.previousAcceleration) / safeDt;
	particle.previousAcceleration = acceleration;

	float nearestDistance = 0.0f;
	const int newAttractorId = findNearestAttractorIndex(particle.position, nearestDistance);
	particle.attractorChanged = particle.attractorId >= 0 && newAttractorId != particle.attractorId;
	particle.attractorId = newAttractorId;
	particle.nearestDist = nearestDistance;

	particle.curvature = 0.0f;
	if(particle.trail.size() < 3) {
		return;
	}

	const glm::vec3& p0 = particle.trail[particle.trail.size() - 3];
	const glm::vec3& p1 = particle.trail[particle.trail.size() - 2];
	const glm::vec3& p2 = particle.trail[particle.trail.size() - 1];
	const glm::vec3 segA = p1 - p0;
	const glm::vec3 segB = p2 - p1;
	const float lenA = glm::length(segA);
	const float lenB = glm::length(segB);
	if(lenA <= std::numeric_limits<float>::epsilon() || lenB <= std::numeric_limits<float>::epsilon()) {
		return;
	}

	const glm::vec3 tangentA = segA / lenA;
	const glm::vec3 tangentB = segB / lenB;
	const float arcLength = 0.5f * (lenA + lenB);
	if(arcLength <= std::numeric_limits<float>::epsilon()) {
		return;
	}

	particle.curvature = glm::length(tangentB - tangentA) / arcLength;
}

void ofApp::updateDisplayedParticles(double deltaSeconds) {
	if(particles.empty()) {
		return;
	}

	const float normalizedDelta = static_cast<float>(std::max(0.0, deltaSeconds) * 60.0);
	const float blend = 1.0f - std::pow(1.0f - ofClamp(particleDisplaySmoothing, 0.0f, 0.999f), normalizedDelta);
	for(auto& particle : particles) {
		particle.displayPosition = glm::mix(particle.displayPosition, particle.position, blend);
		particle.displayVelocity = glm::mix(particle.displayVelocity, particle.velocity, blend);
	}
}

int ofApp::findNearestAttractorIndex(const glm::vec3& position, float& nearestDistance) const {
	nearestDistance = 0.0f;
	if(frameAttractors.empty() || currentFrameIndex >= frameAttractors.size()) {
		return -1;
	}

	const auto& attractors = frameAttractors[currentFrameIndex];
	if(attractors.empty()) {
		return -1;
	}

	int nearestIndex = -1;
	float nearestSquaredDistance = std::numeric_limits<float>::max();
	for(std::size_t i = 0; i < attractors.size(); ++i) {
		const float squaredDistance = glm::distance2(position, attractors[i]);
		if(squaredDistance < nearestSquaredDistance) {
			nearestSquaredDistance = squaredDistance;
			nearestIndex = static_cast<int>(i);
		}
	}

	nearestDistance = std::sqrt(nearestSquaredDistance);
	return nearestIndex;
}

float ofApp::samplePotential(const glm::vec3& position) const {
	return samplePotential(position, currentFrameIndex, currentFrameBlend);
}

float ofApp::samplePotential(const glm::vec3& position, std::size_t frameIndex, float frameBlend) const {
	if(frameAttractors.empty() || frameIndex >= frameAttractors.size()) {
		return 0.0f;
	}

	const auto accumulatePotential = [&](const std::vector<glm::vec3>& attractors) {
		float potential = 0.0f;
		const float denom = 2.0f * sigma * sigma;
		for(const auto& attractor : attractors) {
			const glm::vec3 delta = position - attractor;
			const float squaredDistance = glm::dot(delta, delta);
			potential += -std::exp(-squaredDistance / denom);
		}
		return potential;
	};

	const float currentPotential = accumulatePotential(frameAttractors[frameIndex]);
	if(!framePlaybackEnabled || frameFiles.size() < 2) {
		return currentPotential;
	}

	const std::size_t nextFrameIndex = (frameIndex + 1) % frameAttractors.size();
	const float nextPotential = accumulatePotential(frameAttractors[nextFrameIndex]);
	return glm::mix(currentPotential, nextPotential, frameBlend);
}

glm::vec3 ofApp::sampleForce(const glm::vec3& position) const {
	return sampleForce(position, currentFrameIndex, currentFrameBlend);
}

glm::vec3 ofApp::sampleForce(const glm::vec3& position, std::size_t frameIndex, float frameBlend) const {
	if(frameAttractors.empty() || frameIndex >= frameAttractors.size()) {
		return glm::vec3(0.0f);
	}

	const auto accumulateForce = [&](const std::vector<glm::vec3>& attractors) {
		glm::vec3 force(0.0f);
		const float sigmaSquared = sigma * sigma;
		const float denom = 2.0f * sigmaSquared;
		for(const auto& attractor : attractors) {
			const glm::vec3 delta = position - attractor;
			const float squaredDistance = glm::dot(delta, delta);
			const float weight = std::exp(-squaredDistance / denom);
			force += -(weight / sigmaSquared) * delta;
		}
		return force;
	};

	const glm::vec3 currentForce = accumulateForce(frameAttractors[frameIndex]);
	if(!framePlaybackEnabled || frameFiles.size() < 2) {
		return currentForce;
	}

	const std::size_t nextFrameIndex = (frameIndex + 1) % frameAttractors.size();
	const glm::vec3 nextForce = accumulateForce(frameAttractors[nextFrameIndex]);
	return glm::mix(currentForce, nextForce, frameBlend);
}

glm::vec3 ofApp::randomUnitVector() const {
	glm::vec3 direction(ofRandomf(), ofRandomf(), ofRandomf());
	const float length = glm::length(direction);
	if(length <= std::numeric_limits<float>::epsilon()) {
		return glm::vec3(1.0f, 0.0f, 0.0f);
	}
	return direction / length;
}

glm::vec3 ofApp::sampleValidSpawnPosition() const {
	const auto& attractors = frameAttractors[currentFrameIndex];
	if(!attractors.empty()) {
		const glm::vec3 attractor = attractors[static_cast<std::size_t>(ofRandom(attractors.size()))];
		return attractor + randomUnitVector() * ofRandom(0.05f, 0.18f);
	}

	for(int attempt = 0; attempt < 256; ++attempt) {
		const glm::vec3 candidate(
			ofRandom(worldMin.x, worldMax.x),
			ofRandom(worldMin.y, worldMax.y),
			ofRandom(worldMin.z, worldMax.z)
		);
		if(initialKineticEnergy < -samplePotential(candidate)) {
			return candidate;
		}
	}

	return glm::vec3(
		ofRandom(worldMin.x, worldMax.x),
		ofRandom(worldMin.y, worldMax.y),
		ofRandom(worldMin.z, worldMax.z)
	);
}

float ofApp::computeVelocitySquared() const {
	if(particles.empty()) {
		return 0.0f;
	}

	float sumV2 = 0.0f;
	for(const auto& particle : particles) {
		sumV2 += glm::dot(particle.velocity, particle.velocity);
	}
	return sumV2 / static_cast<float>(particles.size());
}

ofApp::OscMetrics ofApp::buildOscMetrics() const {
	OscMetrics metrics;
	if(particles.empty()) {
		return metrics;
	}

	const SimParticle& particle = particles.front();
	metrics.x = particle.displayPosition.x;
	metrics.y = particle.displayPosition.y;
	metrics.z = particle.displayPosition.z;
	metrics.speed = glm::length(particle.displayVelocity);
	metrics.forceMag = particle.forceMag;
	metrics.depth = particle.depth;
	metrics.curvature = particle.curvature;
	metrics.jerk = particle.jerk;
	metrics.attractorId = particle.attractorId;
	metrics.attractorChanged = particle.attractorChanged;
	metrics.nearestDist = particle.nearestDist;
	metrics.cameraForwardX = cameraForward.x;
	metrics.cameraForwardY = cameraForward.y;
	metrics.cameraForwardZ = cameraForward.z;
	metrics.cameraRightX = cameraRight.x;
	metrics.cameraRightY = cameraRight.y;
	metrics.cameraRightZ = cameraRight.z;
	const glm::vec3 up = glm::normalize(glm::cross(cameraForward, cameraRight));

	if(particle.forceMag > std::numeric_limits<float>::epsilon()) {
		const glm::vec3 forceDirection = particle.forceMag > 0.0f
			? glm::normalize(particle.previousAcceleration)
			: glm::vec3(0.0f);
		metrics.forceLocalX = glm::dot(particle.previousAcceleration, cameraRight);
		metrics.forceLocalY = glm::dot(particle.previousAcceleration, up);
		metrics.forceLocalZ = glm::dot(particle.previousAcceleration, cameraForward);
		metrics.forcePan = glm::dot(forceDirection, cameraRight);
		metrics.forceFront = glm::dot(forceDirection, cameraForward);
	}

	if(currentFrameIndex < frameAttractors.size() &&
	   particle.attractorId >= 0 &&
	   static_cast<std::size_t>(particle.attractorId) < frameAttractors[currentFrameIndex].size()) {
		const glm::vec3 relative = frameAttractors[currentFrameIndex][static_cast<std::size_t>(particle.attractorId)] - particle.position;
		metrics.nearestRelX = glm::dot(relative, cameraRight);
		metrics.nearestRelY = glm::dot(relative, up);
		metrics.nearestRelZ = glm::dot(relative, cameraForward);

		if(particle.nearestDist > std::numeric_limits<float>::epsilon()) {
			const glm::vec3 direction = relative / particle.nearestDist;
			metrics.nearestPan = glm::dot(direction, cameraRight);
			metrics.nearestFront = glm::dot(direction, cameraForward);
		}
	}
	return metrics;
}

std::string ofApp::cameraModeLabel() const {
	switch(cameraMode) {
		case 1:
			return "first-person [C]";
		case 2:
			return "chase [C]";
		default:
			return "orbit [C]";
	}
}

void ofApp::sendVelocitySquaredOsc(float velocitySquared) {
	ofxOscMessage message;
	message.setAddress(oscAddress);
	message.addFloatArg(velocitySquared);
	oscSender.sendMessage(message, false);
}

void ofApp::sendOscMetrics(const OscMetrics& metrics) {
	ofxOscBundle bundle;

	ofxOscMessage xMessage;
	xMessage.setAddress(oscAddress + "/x");
	xMessage.addFloatArg(metrics.x);
	bundle.addMessage(xMessage);

	ofxOscMessage yMessage;
	yMessage.setAddress(oscAddress + "/y");
	yMessage.addFloatArg(metrics.y);
	bundle.addMessage(yMessage);

	ofxOscMessage zMessage;
	zMessage.setAddress(oscAddress + "/z");
	zMessage.addFloatArg(metrics.z);
	bundle.addMessage(zMessage);

	ofxOscMessage speedMessage;
	speedMessage.setAddress(oscAddress + "/speed");
	speedMessage.addFloatArg(metrics.speed);
	bundle.addMessage(speedMessage);

	ofxOscMessage forceMagMessage;
	forceMagMessage.setAddress(oscAddress + "/forceMag");
	forceMagMessage.addFloatArg(metrics.forceMag);
	bundle.addMessage(forceMagMessage);

	ofxOscMessage depthMessage;
	depthMessage.setAddress(oscAddress + "/depth");
	depthMessage.addFloatArg(metrics.depth);
	bundle.addMessage(depthMessage);

	ofxOscMessage curvatureMessage;
	curvatureMessage.setAddress(oscAddress + "/curvature");
	curvatureMessage.addFloatArg(metrics.curvature);
	bundle.addMessage(curvatureMessage);

	ofxOscMessage jerkMessage;
	jerkMessage.setAddress(oscAddress + "/jerk");
	jerkMessage.addFloatArg(metrics.jerk);
	bundle.addMessage(jerkMessage);

	ofxOscMessage attractorIdMessage;
	attractorIdMessage.setAddress(oscAddress + "/attractorId");
	attractorIdMessage.addIntArg(metrics.attractorId);
	bundle.addMessage(attractorIdMessage);

	ofxOscMessage attractorChangedMessage;
	attractorChangedMessage.setAddress(oscAddress + "/attractorChanged");
	attractorChangedMessage.addIntArg(metrics.attractorChanged ? 1 : 0);
	bundle.addMessage(attractorChangedMessage);

	ofxOscMessage nearestDistMessage;
	nearestDistMessage.setAddress(oscAddress + "/nearestDist");
	nearestDistMessage.addFloatArg(metrics.nearestDist);
	bundle.addMessage(nearestDistMessage);

	ofxOscMessage cameraForwardXMessage;
	cameraForwardXMessage.setAddress(oscAddress + "/cameraForwardX");
	cameraForwardXMessage.addFloatArg(metrics.cameraForwardX);
	bundle.addMessage(cameraForwardXMessage);

	ofxOscMessage cameraForwardYMessage;
	cameraForwardYMessage.setAddress(oscAddress + "/cameraForwardY");
	cameraForwardYMessage.addFloatArg(metrics.cameraForwardY);
	bundle.addMessage(cameraForwardYMessage);

	ofxOscMessage cameraForwardZMessage;
	cameraForwardZMessage.setAddress(oscAddress + "/cameraForwardZ");
	cameraForwardZMessage.addFloatArg(metrics.cameraForwardZ);
	bundle.addMessage(cameraForwardZMessage);

	ofxOscMessage cameraRightXMessage;
	cameraRightXMessage.setAddress(oscAddress + "/cameraRightX");
	cameraRightXMessage.addFloatArg(metrics.cameraRightX);
	bundle.addMessage(cameraRightXMessage);

	ofxOscMessage cameraRightYMessage;
	cameraRightYMessage.setAddress(oscAddress + "/cameraRightY");
	cameraRightYMessage.addFloatArg(metrics.cameraRightY);
	bundle.addMessage(cameraRightYMessage);

	ofxOscMessage cameraRightZMessage;
	cameraRightZMessage.setAddress(oscAddress + "/cameraRightZ");
	cameraRightZMessage.addFloatArg(metrics.cameraRightZ);
	bundle.addMessage(cameraRightZMessage);

	ofxOscMessage nearestRelXMessage;
	nearestRelXMessage.setAddress(oscAddress + "/nearestRelX");
	nearestRelXMessage.addFloatArg(metrics.nearestRelX);
	bundle.addMessage(nearestRelXMessage);

	ofxOscMessage nearestRelYMessage;
	nearestRelYMessage.setAddress(oscAddress + "/nearestRelY");
	nearestRelYMessage.addFloatArg(metrics.nearestRelY);
	bundle.addMessage(nearestRelYMessage);

	ofxOscMessage nearestRelZMessage;
	nearestRelZMessage.setAddress(oscAddress + "/nearestRelZ");
	nearestRelZMessage.addFloatArg(metrics.nearestRelZ);
	bundle.addMessage(nearestRelZMessage);

	ofxOscMessage nearestPanMessage;
	nearestPanMessage.setAddress(oscAddress + "/nearestPan");
	nearestPanMessage.addFloatArg(metrics.nearestPan);
	bundle.addMessage(nearestPanMessage);

	ofxOscMessage nearestFrontMessage;
	nearestFrontMessage.setAddress(oscAddress + "/nearestFront");
	nearestFrontMessage.addFloatArg(metrics.nearestFront);
	bundle.addMessage(nearestFrontMessage);

	ofxOscMessage forceLocalXMessage;
	forceLocalXMessage.setAddress(oscAddress + "/forceLocalX");
	forceLocalXMessage.addFloatArg(metrics.forceLocalX);
	bundle.addMessage(forceLocalXMessage);

	ofxOscMessage forceLocalYMessage;
	forceLocalYMessage.setAddress(oscAddress + "/forceLocalY");
	forceLocalYMessage.addFloatArg(metrics.forceLocalY);
	bundle.addMessage(forceLocalYMessage);

	ofxOscMessage forceLocalZMessage;
	forceLocalZMessage.setAddress(oscAddress + "/forceLocalZ");
	forceLocalZMessage.addFloatArg(metrics.forceLocalZ);
	bundle.addMessage(forceLocalZMessage);

	ofxOscMessage forcePanMessage;
	forcePanMessage.setAddress(oscAddress + "/forcePan");
	forcePanMessage.addFloatArg(metrics.forcePan);
	bundle.addMessage(forcePanMessage);

	ofxOscMessage forceFrontMessage;
	forceFrontMessage.setAddress(oscAddress + "/forceFront");
	forceFrontMessage.addFloatArg(metrics.forceFront);
	bundle.addMessage(forceFrontMessage);

	oscSender.sendBundle(bundle);
}

void ofApp::syncGuiToSimulation() {
	const float newSigma = sigmaParam;
	const float newKinetic = kineticParam;
	const float newRetention = retentionParam;
	const float newDt = dtParam;
	const float newParticleRadius = particleRadiusParam;
	const float newTrailAlpha = trailAlphaParam;
	const int newParticleCount = particleCountParam;
	const int newTrailLength = trailLengthParam;
	const int newSubsteps = substepsParam;
	const int newTrailSmoothing = trailSmoothingParam;
	const bool newPointCloudFullResolution = pointCloudFullResParam;
	const bool newShowAttractors = attractorsParam;
	const bool newShowPointCloud = pointCloudParam;
	const bool newShowChaseLead = showChaseLeadParam;
	const bool newShowGui = guiVisibleParam;
	const int newPointCloudDisplayCount = pointCloudDisplayCountParam;

	bool needsParticleReset = false;

	if(sigma != newSigma) {
		sigma = newSigma;
		attractorSphere.setRadius(sigma);
		needsParticleReset = true;
	}
	if(initialKineticEnergy != newKinetic) {
		initialKineticEnergy = newKinetic;
		needsParticleReset = true;
	}
	if(energyRetention != newRetention) {
		energyRetention = newRetention;
	}
	if(dt != newDt) {
		dt = newDt;
	}
	if(particleRadius != newParticleRadius) {
		particleRadius = newParticleRadius;
		particleSphere.setRadius(particleRadius);
	}
	if(trailAlpha != newTrailAlpha) {
		trailAlpha = newTrailAlpha;
	}
	if(particleCount != newParticleCount) {
		particleCount = newParticleCount;
		needsParticleReset = true;
	}
	if(trailLength != newTrailLength) {
		trailLength = newTrailLength;
		for(auto& particle : particles) {
			while(static_cast<int>(particle.trail.size()) > trailLength) {
				particle.trail.pop_front();
			}
			particle.trailDirty = true;
		}
	}
	if(simulationSubsteps != newSubsteps) {
		simulationSubsteps = newSubsteps;
	}
	if(trailSmoothingSize != newTrailSmoothing) {
		trailSmoothingSize = newTrailSmoothing;
		for(auto& particle : particles) {
			particle.trailDirty = true;
		}
	}
	if(pointCloudFullResolution != newPointCloudFullResolution) {
		pointCloudFullResolution = newPointCloudFullResolution;
		syncFrameState();
	}

	showAttractors = newShowAttractors;
	showPointCloud = newShowPointCloud;
	showChaseLeadParticle = newShowChaseLead;
	showGui = newShowGui;

	if(lastPointCloudDisplayCount != newPointCloudDisplayCount) {
		lastPointCloudDisplayCount = newPointCloudDisplayCount;
		syncFrameState();
	}

	if(needsParticleReset) {
		resetParticles();
	}
}
