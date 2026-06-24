#pragma once

#include "ofMain.h"
#include "ofxGui.h"
#include "ofxOsc.h"
#include "loader.h"

#include <deque>
#include <filesystem>
#include <future>
#include <limits>
#include <optional>
#include <string>
#include <vector>

class ofApp : public ofBaseApp {
public:
	explicit ofApp(std::string directoryPath);

	void setup() override;
	void update() override;
	void draw() override;
	void exit() override;

	void keyPressed(int key) override;
	void windowResized(int w, int h) override;

private:
	struct SimParticle {
		glm::vec3 position = glm::vec3(0.0f);
		glm::vec3 velocity = glm::vec3(0.0f);
		glm::vec3 displayPosition = glm::vec3(0.0f);
		glm::vec3 displayVelocity = glm::vec3(0.0f);
		glm::vec3 previousAcceleration = glm::vec3(0.0f);
		float curvature = 0.0f;
		float jerk = 0.0f;
		float forceMag = 0.0f;
		float speed = 0.0f;
		float depth = 0.0f;
		float nearestDist = 0.0f;
		int attractorId = -1;
		bool attractorChanged = false;
		std::deque<glm::vec3> trail;
		ofPolyline cachedTrail;
		ofPolyline cachedSmoothedTrail;
		bool trailDirty = true;
		ofColor color = ofColor::white;
	};

	struct OscMetrics {
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;
		float speed = 0.0f;
		float forceMag = 0.0f;
		float depth = 0.0f;
		float curvature = 0.0f;
		float jerk = 0.0f;
		int attractorId = -1;
		bool attractorChanged = false;
		float nearestDist = 0.0f;
		float cameraForwardX = 0.0f;
		float cameraForwardY = 0.0f;
		float cameraForwardZ = -1.0f;
		float cameraRightX = 1.0f;
		float cameraRightY = 0.0f;
		float cameraRightZ = 0.0f;
		float nearestRelX = 0.0f;
		float nearestRelY = 0.0f;
		float nearestRelZ = 0.0f;
		float nearestPan = 0.0f;
		float nearestFront = 0.0f;
		float forceLocalX = 0.0f;
		float forceLocalY = 0.0f;
		float forceLocalZ = 0.0f;
		float forcePan = 0.0f;
		float forceFront = 0.0f;
	};

	struct PrefetchedFrameData {
		std::size_t frameIndex = std::numeric_limits<std::size_t>::max();
		std::vector<glm::vec3> positions;
	};

	bool preloadAllFrameData();
	std::filesystem::path buildCacheDirectory() const;
	bool loadPreprocessedCache(const std::filesystem::path& cacheDir);
	bool loadCachedFrameData(
		std::size_t frameIndex,
		std::size_t& particleCount,
		std::vector<glm::vec3>* positions,
		std::vector<glm::vec3>* attractors
	) const;
	bool writePreprocessedCache(
		const std::filesystem::path& cacheDir,
		const std::vector<ParticleFrame>& loadedFrames,
		const glm::vec3& rawMin,
		const glm::vec3& rawMax,
		std::size_t maxParticleCount
	) const;
	bool loadRenderFrame(std::size_t frameIndex);
	bool loadNextRenderFrame(std::size_t frameIndex);
	void uploadNextRenderFrame(std::size_t frameIndex, const std::vector<glm::vec3>& positions);
	void populateTextureFromPositions(const std::vector<glm::vec3>& positions);
	void rebuildDrawMesh(std::size_t particleCount);
	std::vector<glm::vec3> compressFrameAttractors(const std::vector<glm::vec3>& points) const;
	std::size_t getDisplayParticleCount(std::size_t particleCount) const;
	std::size_t getInterpolatedParticleCount() const;
	float getRenderBlend() const;
	float getSimulationBlend() const;
	void syncFrameState();
	void resetParticles();
	void respawnParticle(SimParticle& particle);
	void rebuildParticleTrailCache(SimParticle& particle);
	void stepSimulation(std::size_t frameIndex, float frameBlend);
	void updateCameraFromParticle();
	void updateParticleMetrics(SimParticle& particle, const glm::vec3& force);
	void updateDisplayedParticles(double deltaSeconds);
	int findNearestAttractorIndex(const glm::vec3& position, float& nearestDistance) const;
	float samplePotential(const glm::vec3& position) const;
	float samplePotential(const glm::vec3& position, std::size_t frameIndex, float frameBlend) const;
	glm::vec3 sampleForce(const glm::vec3& position) const;
	glm::vec3 sampleForce(const glm::vec3& position, std::size_t frameIndex, float frameBlend) const;
	glm::vec3 randomUnitVector() const;
	glm::vec3 sampleValidSpawnPosition() const;
	float computeVelocitySquared() const;
	OscMetrics buildOscMetrics() const;
	std::string cameraModeLabel() const;
	void sendVelocitySquaredOsc(float velocitySquared);
	void sendOscMetrics(const OscMetrics& metrics);
	void syncGuiToSimulation();
	void beginNextFramePrefetch(std::size_t frameIndex);
	void finishNextFramePrefetch();
	void updatePlaybackPosition(double deltaSeconds);
	void applyPlaybackPosition(bool reloadRenderFrame);
	void frameStateForPosition(double playbackPosition, std::size_t& frameIndex, float& frameBlend) const;

	std::string directoryPath;
	ParticleSequenceLoader sequenceLoader;
	std::vector<ParticleFrame> frameFiles;

	ofEasyCam cam;
	ofVboMesh drawMesh;
	ofShader pointShader;
	ofTexture frameTexture;
	ofTexture nextFrameTexture;
	std::future<PrefetchedFrameData> nextFramePrefetchFuture;
	std::optional<PrefetchedFrameData> stagedNextFrameData;
	std::vector<std::size_t> frameParticleCounts;
	std::vector<std::vector<glm::vec3>> frameAttractors;
	std::vector<SimParticle> particles;

	ofSpherePrimitive particleSphere;
	ofSpherePrimitive attractorSphere;
	ofSpherePrimitive attractorCoreSphere;
	ofxOscSender oscSender;
	ofxPanel gui;
	ofParameterGroup guiParams;
	ofParameter<float> sigmaParam;
	ofParameter<float> kineticParam;
	ofParameter<float> retentionParam;
	ofParameter<float> dtParam;
	ofParameter<float> particleRadiusParam;
	ofParameter<float> trailAlphaParam;
	ofParameter<int> particleCountParam;
	ofParameter<int> trailLengthParam;
	ofParameter<int> substepsParam;
	ofParameter<int> trailSmoothingParam;
	ofParameter<float> pointCloudSizeParam;
	ofParameter<bool> pointCloudFullResParam;
	ofParameter<int> pointCloudDisplayCountParam;
	ofParameter<bool> attractorsParam;
	ofParameter<bool> pointCloudParam;
	ofParameter<bool> showChaseLeadParam;
	ofParameter<bool> guiVisibleParam;

	std::size_t currentFrameIndex = 0;
	std::size_t currentParticleCount = 0;
	std::size_t currentDisplayParticleCount = 0;
	std::size_t maxParticleCount = 0;
	std::size_t loadedRenderFrameIndex = std::numeric_limits<std::size_t>::max();
	std::size_t loadedNextRenderFrameIndex = std::numeric_limits<std::size_t>::max();
	int textureWidth = 1;
	int textureHeight = 1;
	glm::vec3 sequenceCenter = glm::vec3(0.0f);
	glm::vec3 worldMin = glm::vec3(-1.0f);
	glm::vec3 worldMax = glm::vec3(1.0f);
	float pointCloudPeriodicExtent = 0.0f;
	std::filesystem::path cacheDirectory;
	bool framePlaybackEnabled = true;
	bool simulationPaused = false;
	bool showAttractors = false;
	bool showPointCloud = true;
	bool showGui = true;
	bool showChaseLeadParticle = true;
	bool pointCloudFullResolution = true;
	int cameraMode = 0;
	float frameInterval = 0.12f;
	float lastFrameChangeTime = 0.0f;
	float currentFrameBlend = 0.0f;
	float lastUpdateTime = 0.0f;
	double playbackFramePosition = 0.0;
	std::size_t displayStride = 1;
	int lastPointCloudDisplayCount = 0;

	int particleCount = 1;
	int trailLength = 12000;
	int simulationSubsteps = 2;
	int trailSmoothingSize = 8;
	int maxTrailDrawPoints = 2500;
	int maxLoadedAttractors = 4000;
	float sigma = 0.45f;
	float particleMass = 1.0f;
	float initialKineticEnergy = 0.11f;
	float energyRetention = 0.999f;
	float dt = 0.0005f;
	float particleRadius = 0.005f;
	float trailAlpha = 140.0f;
	float currentVelocitySquared = 0.0f;
	glm::vec3 cameraForward = glm::vec3(0.0f, 0.0f, -1.0f);
	glm::vec3 cameraRight = glm::vec3(1.0f, 0.0f, 0.0f);
	float firstPersonLookAhead = 0.16f;
	float firstPersonEyeOffset = 0.012f;
	float chaseCameraDistance = 0.18f;
	float chaseCameraHeight = 0.05f;
	float chaseLookAhead = 0.22f;
	float cameraTurnSmoothing = 0.14f;
	float particleDisplaySmoothing = 0.32f;
	float cameraPositionSmoothing = 0.2f;
	float cameraTargetSmoothing = 0.24f;
	glm::vec3 smoothedCameraPosition = glm::vec3(0.0f);
	glm::vec3 smoothedCameraTarget = glm::vec3(0.0f);
	bool cameraStateInitialized = false;
	float fpsSmoothed = 0.0f;
	float frameTimeMsSmoothed = 0.0f;
	float updateTimeMsSmoothed = 0.0f;
	float simulationTimeMsSmoothed = 0.0f;
	float drawTimeMsSmoothed = 0.0f;

	std::string oscHost = "127.0.0.1";
	int oscPort = 57120;
	std::string oscAddress = "/ptsm/v2";
};
